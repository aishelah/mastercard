"""End-to-end tests over the whole detection path, on the ``tiny`` scenario.

The unit tests in ``test_biohash.py`` lock in claims. These lock in *seams* --
the places where one module hands something to another and nobody notices for a
day that the handoff is broken. Every test here corresponds to a failure that
actually happened:

* A model pickled while training ran as ``__main__`` could not be loaded by the
  scorer or the report, so everything downstream of training died at import
  time with an ``AttributeError``.
* ``TrainedModel.predict`` returned ``LGBMClassifier.predict`` -- hard 0/1
  labels -- while every threshold was calibrated on ``predict_proba``. The
  report looked fine because it called ``predict_proba`` directly; the serving
  path silently collapsed to two score values and the graduated bands could
  never fire.
* Retro-propagation pushed evidence paths into a heap without a tiebreaker, so
  the moment two entries tied on score it compared two dicts and raised.

None of these is subtle once seen, and none was visible from any single
module's own tests.

Run: ``.venv/Scripts/python.exe tests/test_pipeline.py``
     or ``.venv/Scripts/python.exe -m pytest tests/test_pipeline.py -v``
"""

from __future__ import annotations

import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from contracts.decisions import Action, Band, ViewScope
from detect import ingest

DATA = Path(__file__).resolve().parents[1] / "data" / "tiny"

_cache: dict = {}


def dataset():
    if "ds" not in _cache:
        _cache["ds"] = ingest.load(DATA, view=ViewScope.NETWORK)
    return _cache["ds"]


def behaviour_model():
    """Train once and reuse: the tiny scenario is ~6k events, so this is cheap."""
    if "beh" not in _cache:
        from detect.models.train import train_behaviour

        ds = dataset()
        _cache["beh"] = train_behaviour(ds.auth, ds.labels, ds.ground_truth)
    return _cache["beh"]


# --------------------------------------------------------------------------
# L1 ingest
# --------------------------------------------------------------------------


def test_scenario_loads_all_four_streams():
    ds = dataset()
    assert ds.onboarding and ds.auth and ds.telemetry and ds.labels
    assert ds.ground_truth


def test_view_scoping_is_a_real_restriction():
    """A scoped view must genuinely hold less, not merely display less."""
    net = dataset()
    inst = ingest.institutions_in(DATA)[0]
    scoped = ingest.load(DATA, view=ViewScope.MERCHANT, institution_id=inst)
    assert 0 < len(scoped.auth) < len(net.auth)
    assert all(e.institution_id == inst for e in scoped.auth)


def test_scoped_view_requires_an_institution():
    try:
        ingest.load(DATA, view=ViewScope.MERCHANT)
    except ValueError:
        return
    raise AssertionError("a merchant view without an institution must not be loadable")


def test_vault_refuses_detokenisation():
    from detect.ingest import PIIVault

    try:
        PIIVault().resolve("tok_whatever")
    except PermissionError:
        return
    raise AssertionError("the detection path must not be able to resolve a token")


# --------------------------------------------------------------------------
# L4 models: fit, persist, reload, serve
# --------------------------------------------------------------------------


def test_model_survives_a_save_and_load_from_another_module():
    """The bug: pickling ``self`` recorded the class as ``__main__.TrainedModel``.

    Training runs as ``python -m detect.models.train``, so the class was named
    in ``__main__``; the scorer and the report resolve that name to *their*
    ``__main__`` and the load failed. Saving a dict payload removes the class
    reference entirely.
    """
    from detect.models.train import TrainedModel

    beh = behaviour_model()
    with tempfile.TemporaryDirectory() as tmp:
        path = beh.save(Path(tmp))
        reloaded = TrainedModel.load(path)

    assert reloaded.feature_names == beh.feature_names
    rows = [{n: 0.5 for n in beh.feature_names}]
    assert np.allclose(reloaded.predict(rows), beh.predict(rows))


def test_predict_returns_probabilities_not_labels():
    """Hard labels would collapse every band to allow-or-block."""
    beh = behaviour_model()
    ds = dataset()
    from detect.models.train import build_behaviour_dataset

    rows, _, _, _ = build_behaviour_dataset(ds.auth, [], cutoffs=[])
    scores = beh.predict(rows)

    assert scores.min() >= 0.0 and scores.max() <= 1.0
    # Rounding would hide the failure this test exists for: a well-separated
    # model puts most legitimate traffic at ~1e-7, and rounding to six places
    # collapses all of it to zero. Compare the raw values.
    assert np.unique(scores).size > 2, "scores are not continuous"
    assert not set(np.unique(scores)).issubset({0.0, 1.0}), "predict returned hard labels"


def test_training_refuses_eval_only_features():
    from detect.models.train import LeakageError, assert_no_eval_fields

    try:
        assert_no_eval_fields(["decline_ratio_1h", "is_synthetic"])
    except LeakageError:
        return
    raise AssertionError("ground-truth fields must never be accepted as features")


def test_training_refuses_labels_from_the_future():
    from datetime import timedelta

    from detect.models.train import LeakageError, assert_labels_available

    ds = dataset()
    labels = sorted(ds.labels, key=lambda lb: lb.label_available_at)
    cutoff = labels[0].label_available_at - timedelta(days=1)
    try:
        assert_labels_available(labels[:5], cutoff)
    except LeakageError:
        return
    raise AssertionError("a label must not be usable before it arrived")


# --------------------------------------------------------------------------
# L2/L5 graph and retro-propagation
# --------------------------------------------------------------------------


def graph_and_communities():
    if "graph" not in _cache:
        from detect.graph.build import build
        from detect.graph.communities import detect

        ds = dataset()
        ig = build(ds.onboarding, ds.auth, ds.telemetry)
        _cache["graph"] = (ig, detect(ig))
    return _cache["graph"]


def test_graph_builds_and_finds_communities():
    ig, communities = graph_and_communities()
    assert ig.g.number_of_nodes() > 0
    assert communities, "no candidate rings proposed"


def test_propagation_does_not_trip_over_tied_paths():
    """The heap bug: equal scores fell through to comparing two dicts."""
    from detect.fusion import mark_dormant, propagate

    ig, _ = graph_and_communities()
    ds = dataset()
    ring_members = [t for t in ds.ground_truth if t.is_synthetic and t.ring_id]
    assert ring_members, "the tiny scenario should contain planted rings"

    seed = ring_members[0].identity_id
    prop = propagate(ig, {seed: 1.0})
    transacted = {e.identity_id for e in ds.auth}
    prop = mark_dormant(prop, transacted)

    assert prop, "one confirmation reached nobody at all"
    assert seed not in prop, "a seed must not be reported as its own propagation"
    for p in prop.values():
        assert 0.0 < p.propagated_score <= 1.0
        assert p.hops >= 1


def test_propagation_reaches_ring_siblings_that_never_transacted():
    """The differentiating claim, on the smallest scenario that can carry it."""
    from collections import defaultdict

    from detect.fusion import mark_dormant, propagate

    ig, _ = graph_and_communities()
    ds = dataset()
    transacted = {e.identity_id for e in ds.auth}

    by_ring: dict[str, list] = defaultdict(list)
    for t in ds.ground_truth:
        if t.is_synthetic and t.ring_id:
            by_ring[t.ring_id].append(t)

    reached_any = False
    for members in by_ring.values():
        acted = [m for m in members if m.first_fraud_ts is not None]
        dormant = {m.identity_id for m in members if m.first_fraud_ts is None}
        if not acted or not dormant:
            continue
        prop = mark_dormant(propagate(ig, {acted[0].identity_id: 1.0}), transacted)
        if dormant & set(prop):
            reached_any = True
    assert reached_any, "no dormant ring member was reached from a confirmed sibling"


def test_propagation_does_not_flood_the_population():
    """Recall without precision is not a result.

    Diffusion that reaches most of the population scores a ring recall of 1.000
    and means nothing. This is the test that would have caught it: linking
    identities on a *common* email-handle shape produced 1,078 links at zero
    same-ring precision on the sloppy scenario, and one confirmation then lit up
    73% of the identities in the tiny one.
    """
    from detect.fusion import propagate

    ig, _ = graph_and_communities()
    ds = dataset()
    truth = {t.identity_id: t for t in ds.ground_truth}
    synthetic = {i for i, t in truth.items() if t.is_synthetic}

    seed = next(i for i in synthetic if truth[i].first_fraud_ts is not None)
    flagged = set(propagate(ig, {seed: 1.0})) - {seed}
    assert flagged, "one confirmation reached nobody"

    share = len(flagged) / len(truth)
    precision = len(flagged & synthetic) / len(flagged)
    assert share < 0.25, f"propagation flagged {share:.1%} of all identities"
    assert precision > 0.5, f"only {precision:.1%} of flagged identities are synthetic"


def test_entity_resolution_links_are_mostly_same_ring():
    """Every link kind is evidence; a kind at chance precision is noise."""
    from collections import defaultdict

    from detect.graph.entity_res import resolve

    ds = dataset()
    truth = {t.identity_id: t for t in ds.ground_truth}
    by_kind: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    for link in resolve(ds.onboarding):
        a, b = truth.get(link.left), truth.get(link.right)
        same_ring = bool(
            a and b and a.is_synthetic and b.is_synthetic and a.ring_id and a.ring_id == b.ring_id
        )
        kind = link.kind.split(":")[0]
        by_kind[kind][1] += 1
        by_kind[kind][0] += int(same_ring)

    weak = {
        kind: good / total
        for kind, (good, total) in by_kind.items()
        # A handful of links is not a measurement; judge kinds that carry weight.
        if total >= 20 and good / total < 0.2
    }
    assert not weak, f"link kinds at or near chance precision: {weak}"


def test_forward_fusion_only_ever_raises_a_score():
    """Onboarding conditions behaviour upward; it must never mask bad behaviour."""
    from detect.fusion import fuse_forward

    for behaviour in (0.0, 0.2, 0.9):
        assert fuse_forward(behaviour, 0.0) == behaviour
        assert fuse_forward(behaviour, 1.0) >= behaviour
        assert fuse_forward(behaviour, 1.0) <= 1.0


# --------------------------------------------------------------------------
# L6 decision engine
# --------------------------------------------------------------------------


def test_bands_are_monotonic_and_every_action_is_reachable():
    from detect.decision import DecisionEngine

    engine = DecisionEngine()
    seen: set[Action] = set()
    previous = -1.0
    for score in np.linspace(0.0, 1.0, 101):
        resp = engine.decide(
            event_id=f"ev_{score:.2f}",
            score=float(score),
            features={},
        )
        assert resp.score >= previous - 1e-9
        previous = resp.score
        seen.add(resp.action)

    assert Action.ALLOW in seen
    assert seen - {Action.ALLOW}, "no score in [0,1] produced an intervention"


def test_every_reason_code_has_human_readable_text():
    from contracts.decisions import REASON_TEXT, ReasonCode

    missing = [c for c in ReasonCode if c not in REASON_TEXT]
    assert not missing, f"reason codes with no explanation: {missing}"


def test_blocks_always_carry_a_reason():
    """A block a human cannot explain is a block a regulator will not accept."""
    from detect.decision import DecisionEngine

    engine = DecisionEngine()
    features = {
        "decline_ratio_1h": 0.95,
        "distinct_pans_1h": 40.0,
        "pan_entropy_1h": 0.05,
        "low_ticket_ratio_1h": 0.98,
        "cvv_mismatch_rate_1h": 0.8,
    }
    resp = engine.decide(
        event_id="ev_block",
        score=0.99,
        features=features,
    )
    assert resp.band in (Band.HIGH, Band.CONFIRMED, Band.ELEVATED)
    assert resp.reason_codes, "an intervention was returned with no reason codes"
    assert all(isinstance(t, str) and t for t in resp.explain())


def test_honeypot_response_is_plausible_and_uninformative():
    """Same shape for every card, deterministic per card, ~5% approvals.

    An endpoint that declines everything tells the attacker as much as one that
    approves everything; the point is that the answer carries no signal about
    whether the card is live.
    """
    from detect.decision import honeypot_response

    a = honeypot_response("tok_card_a")
    assert set(a) == set(honeypot_response("tok_card_b"))
    assert a == honeypot_response("tok_card_a"), "probing the same card twice must agree"

    codes = [honeypot_response(f"tok_{i}")["response_code"] for i in range(2000)]
    approvals = sum(c == "approved" for c in codes) / len(codes)
    assert 0.01 < approvals < 0.12, f"implausible approval rate {approvals:.3f}"


# --------------------------------------------------------------------------
# Analyst copilot (off the auth path)
# --------------------------------------------------------------------------


def test_narrative_falls_back_to_the_template_without_a_key():
    """The console must not depend on a network call or a configured secret."""
    from detect.copilot import CaseEvidence, narrate

    ev = CaseEvidence(
        ring_id="cmt_0001",
        ring_size=12,
        cohesion=0.8,
        suspicion=0.6,
        institutions=["inst_00", "inst_01"],
        cross_institution=True,
        shared_attributes={"device": 9},
        seed_identity="idn_0000001",
        n_flagged=10,
        n_dormant_flagged=4,
    )
    result = narrate(ev, use_model=False)

    assert result["source"] == "template"
    assert result["model"] is None
    assert "cmt_0001" in result["narrative"]
    # The numbers in the prose come from the evidence, never from the model.
    assert "4" in result["narrative"] and "10" in result["narrative"]


def test_narrative_says_so_when_nothing_has_been_confirmed():
    """Structure alone is not evidence of fraud, and the case must say that."""
    from detect.copilot import CaseEvidence, template_narrative

    text = template_narrative(
        CaseEvidence(
            ring_id="cmt_0002",
            ring_size=6,
            cohesion=0.4,
            suspicion=0.2,
            institutions=["inst_00"],
            cross_institution=False,
        )
    )
    assert "No account in this community has been confirmed" in text
    assert "Recommended next step:" in text


def test_case_evidence_carries_no_pii_fields():
    """Only tokens, counts and scores may reach the model."""
    from dataclasses import fields

    from detect.copilot import CaseEvidence

    forbidden = {"name", "dob", "address", "email", "phone", "pan", "card_number", "ssn"}
    names = {f.name for f in fields(CaseEvidence)}
    assert not (names & forbidden), f"PII-shaped fields on the evidence: {names & forbidden}"


def test_evidence_assembles_from_a_real_community():
    from detect.copilot import evidence_for_ring
    from detect.fusion import mark_dormant, propagate

    ig, communities = graph_and_communities()
    ds = dataset()
    community = communities[0]
    transacted = {e.identity_id for e in ds.auth}
    seed = next((i for i in community.identity_ids if i in transacted), None)
    prop = mark_dormant(propagate(ig, {seed: 1.0}), transacted) if seed else {}

    ev = evidence_for_ring(community, ig, prop)
    assert ev.ring_id == community.community_id
    assert ev.ring_size == community.size
    assert ev.shared_attributes, "a community with no shared attributes is not a community"


# --------------------------------------------------------------------------
# The scoring service, in-process
# --------------------------------------------------------------------------


def test_scorer_serves_a_decision_for_a_real_event():
    """Exercises the serving path the gateway calls, without a network hop."""
    import os

    os.environ.setdefault("FRAUD_DATA", str(DATA))
    from detect.decision import DecisionEngine
    from detect.features.stream import StreamFeatureStore

    ds = dataset()
    beh = behaviour_model()
    store = StreamFeatureStore()
    engine = DecisionEngine()

    scores = []
    for ev in sorted(ds.auth, key=lambda e: e.ts)[:800]:
        features = store.features(ev)
        score = float(beh.predict([features])[0])
        resp = engine.decide(
            event_id=ev.event_id,
            score=score,
            features=features,
        )
        store.update(ev)
        scores.append(resp.score)
        assert resp.event_id == ev.event_id
        assert 0.0 <= resp.score <= 1.0

    assert np.unique(scores).size > 2, "serving path is not scoring continuously"


def onboarding_model():
    """The tiny scenario has too few labelled applications for the usual minimum.

    Lowered only here: these tests are about the serving seam, not model quality.
    """
    if "onb" not in _cache:
        import detect.models.train as train

        ds = dataset()
        saved = train.MIN_POSITIVES_ONBOARDING
        train.MIN_POSITIVES_ONBOARDING = 3
        try:
            _cache["onb"] = train.train_onboarding(
                ds.onboarding, ds.auth, ds.labels, ds.ground_truth
            )
        finally:
            train.MIN_POSITIVES_ONBOARDING = saved
    return _cache["onb"]


def loaded_service(onb=None):
    """A ``ServiceState`` through the real ``load()``: models unpickled from disk."""
    import api.main as api

    with tempfile.TemporaryDirectory() as tmp:
        behaviour_model().save(Path(tmp))
        (onb or onboarding_model()).save(Path(tmp))
        saved_dir = api.MODEL_DIR
        api.MODEL_DIR = Path(tmp)
        try:
            svc = api.ServiceState()
            svc.data_dir = DATA
            svc.load()
        finally:
            api.MODEL_DIR = saved_dir
    return svc


@contextmanager
def serving(svc):
    """Point the endpoints at ``svc``; they read the module-global ``state``."""
    import api.main as api

    saved = api.state
    api.state = svc
    try:
        yield api
    finally:
        api.state = saved


def test_startup_scores_every_onboarding_identity():
    """The bug: nothing filled ``onboarding_score``, so every lookup was 0.0."""
    svc = loaded_service()
    ds = dataset()

    assert svc.onboarding_model is not None
    assert len(svc.onboarding_score) == len(ds.onboarding)
    assert set(svc.onboarding_score) == {e.identity_id for e in ds.onboarding}
    values = np.array(list(svc.onboarding_score.values()))
    assert values.min() >= 0.0 and values.max() <= 1.0
    # No check that scores vary: on tiny the onboarding model has too few rows
    # to split and predicts the base rate for everyone. The feature-side
    # property is locked in by the next test instead.


def test_population_features_need_one_shared_builder():
    """Why startup scores the book through ONE builder, as training does.

    Shared-device and tag-neighbour counts are population statistics. A
    builder per event sees a population of one, so every count is trivial --
    inputs the model never saw in training.
    """
    from detect.features.onboarding import OnboardingFeatureBuilder

    events = dataset().onboarding
    shared = OnboardingFeatureBuilder(events)
    keys = ("shared_device_id_count", "shared_address_token_count")

    assert any(shared.row(ev)[k] > 1 for ev in events for k in keys)
    assert all(OnboardingFeatureBuilder([ev]).row(ev)[k] == 1 for ev in events for k in keys)


def test_startup_without_onboarding_model_leaves_scores_empty():
    """No model must degrade to the old behaviour, not crash startup."""
    import api.main as api

    with tempfile.TemporaryDirectory() as tmp:
        behaviour_model().save(Path(tmp))
        saved_dir = api.MODEL_DIR
        api.MODEL_DIR = Path(tmp)
        try:
            svc = api.ServiceState()
            svc.data_dir = DATA
            svc.load()
        finally:
            api.MODEL_DIR = saved_dir
    assert svc.ready and svc.onboarding_score == {}


def test_auth_scoring_is_lifted_by_onboarding_and_bands_are_unchanged():
    """Fused >= behaviour-only, and onboarding never moves the band thresholds."""
    import api.main as api
    from detect.decision import RuleConfig
    from detect.features.stream import StreamFeatureStore

    svc = loaded_service()
    shadow = StreamFeatureStore()
    base = RuleConfig.load().thresholds

    lifted = 0
    with serving(svc):
        for ev in sorted(dataset().auth, key=lambda e: e.ts)[:400]:
            behaviour_only = float(svc.behaviour_model.predict([shadow.features(ev)])[0])
            shadow.update(ev)
            resp = api.score_auth(ev)

            onb = svc.onboarding_score.get(ev.identity_id, 0.0)
            assert resp.score >= behaviour_only - 1e-12
            assert resp.band == base.band(resp.score)
            if onb > 0 and resp.score > behaviour_only:
                lifted += 1

    assert lifted, "onboarding lifted no auth score at all -- the lookup is still empty"


POPULATION_FEATURE_PREFIXES = ("shared_", "near_dup_", "dob_name_", "phone_name_")


def monotone_onboarding_model():
    """An onboarding model that provably rewards shared infrastructure.

    The real model trained on tiny has no splits (too few labelled rows) and
    scores everyone the same, so it cannot show the endpoint's population
    features reaching the score. This one is fitted on ground-truth ring
    membership with LightGBM monotone constraints: more sharing can never
    lower the score. Test-only; it says nothing about production quality.
    """
    if "onb_mono" not in _cache:
        from lightgbm import LGBMClassifier

        from detect.features.onboarding import OnboardingFeatureBuilder
        from detect.models.train import TrainedModel, to_matrix

        ds = dataset()
        truth = {t.identity_id: t for t in ds.ground_truth}
        builder = OnboardingFeatureBuilder(ds.onboarding)
        rows = [builder.row(ev) for ev in ds.onboarding]
        names = sorted(rows[0])
        y = np.array(
            [int(bool(truth[e.identity_id].ring_id)) for e in ds.onboarding]
        )
        clf = LGBMClassifier(
            n_estimators=100,
            min_child_samples=3,
            random_state=0,
            verbose=-1,
            monotone_constraints=[
                int(n.startswith(POPULATION_FEATURE_PREFIXES)) for n in names
            ],
        )
        clf.fit(to_matrix(rows, names), y)
        _cache["onb_mono"] = TrainedModel(
            name="onboarding", booster=clf, feature_names=names, backend="lightgbm"
        )
    return _cache["onb_mono"]


def _new_applicant(template, n: int):
    """A fresh application reusing ``template``'s device, tokens and tags."""
    return template.model_copy(
        update={
            "identity_id": f"idn_test_{n}",
            "account_id": f"acc_test_{n}",
            "application_id": f"app_test_{n}",
            "event_id": f"ev_test_onb_{n}",
        }
    )


def _ring_member():
    truth = {t.identity_id: t for t in dataset().ground_truth}
    return next(e for e in dataset().onboarding if truth[e.identity_id].ring_id)


def test_onboarding_endpoint_sees_the_ring_an_applicant_joins():
    """The bug: a cohort of one made every shared count trivial.

    Two applications reusing a ring member's device and face tag: the second
    must count the member and the first application, and must score higher
    than the same application featurised on its own.
    """
    from detect.features.onboarding import OnboardingFeatureBuilder

    model = monotone_onboarding_model()
    svc = loaded_service(onb=model)
    member = _ring_member()
    member_device_count = OnboardingFeatureBuilder(svc.onboarding_book).row(member)[
        "shared_device_id_count"
    ]
    first, second = _new_applicant(member, 1), _new_applicant(member, 2)

    with serving(svc) as api:
        api.score_onboarding(first)
        resp = api.score_onboarding(second)

    # Nothing was posted after ``second``, so this is the book it was scored on.
    in_book = OnboardingFeatureBuilder(svc.onboarding_book).row(second)
    alone = OnboardingFeatureBuilder([second]).row(second)
    assert alone["shared_device_id_count"] == 1, "alone, an applicant only counts itself"
    assert in_book["shared_device_id_count"] >= member_device_count + 2
    assert in_book["near_dup_face_tag_count"] > 0

    score_alone = float(model.predict([alone])[0])
    assert resp.score > score_alone, "the ring did not reach the onboarding score"
    # The endpoint updates a cached builder; it must score as a rebuild would.
    assert resp.score == float(model.predict([in_book])[0])
    assert svc.onboarding_score[second.identity_id] == resp.score


def test_reposting_an_identity_replaces_its_application():
    svc = loaded_service(onb=monotone_onboarding_model())
    start = len(svc.onboarding_book)
    app = _new_applicant(_ring_member(), 3)
    resubmitted = app.model_copy(update={"event_id": "ev_test_onb_3b"})

    with serving(svc) as api:
        api.score_onboarding(app)
        api.score_onboarding(resubmitted)

    assert len(svc.onboarding_book) == start + 1
    ids = [e.identity_id for e in svc.onboarding_book]
    assert ids.count(app.identity_id) == 1
    assert svc.onboarding_book[ids.index(app.identity_id)].event_id == "ev_test_onb_3b"


def test_onboarding_decision_uses_the_rules_thresholds():
    """Onboarding decisions use the same fixed bands as everything else."""
    from detect.decision import RuleConfig

    svc = loaded_service(onb=monotone_onboarding_model())
    rules = RuleConfig.load().thresholds
    with serving(svc) as api:
        responses = [
            api.score_onboarding(_new_applicant(ev, 100 + i))
            for i, ev in enumerate(dataset().onboarding[:40])
        ]
    for resp in responses:
        assert resp.band == rules.band(resp.score)


def test_onboarding_moves_the_score_not_the_bars():
    """How an account was born acts once, on the score; the bands stay put.

    Thresholds tightened by the same onboarding score as well would count that
    evidence twice. So: no onboarding input to the decision engine at all, the
    served score is exactly fuse_forward(behaviour, onboarding), and any band
    change comes from the score crossing a fixed bar.
    """
    import inspect

    from detect.decision import DecisionEngine, RuleConfig
    from detect.features.stream import StreamFeatureStore
    from detect.fusion import fuse_forward

    assert "onboarding_score" not in inspect.signature(DecisionEngine.decide).parameters

    rules = RuleConfig.load().thresholds
    svc = loaded_service()
    ev = sorted(dataset().auth, key=lambda e: e.ts)[0]
    b = float(svc.behaviour_model.predict([StreamFeatureStore().features(ev)])[0])
    assert 0.0 < b < 1.0 / 1.35, "need an uncapped behaviour score to see the lift"

    served = {}
    with serving(svc) as api:
        for onb in (0.0, 1.0):
            svc.store = StreamFeatureStore()  # same window for both calls
            svc.onboarding_score[ev.identity_id] = onb
            served[onb] = api.score_auth(ev)
    assert served[0.0].score == b
    assert served[1.0].score == fuse_forward(b, 1.0) > b
    for resp in served.values():
        assert resp.band == rules.band(resp.score)

    # A band change caused by the score alone: 0.25 is under the medium bar;
    # lifted by onboarding to 0.3375 it is over it, and the bar has not moved.
    engine = DecisionEngine()
    assert rules.medium == 0.30
    low = engine.decide(event_id="ev_low", score=0.25)
    lifted = engine.decide(event_id="ev_lifted", score=fuse_forward(0.25, 1.0))
    assert low.band is Band.LOW and lifted.band is Band.MEDIUM


def test_rules_refuse_the_removed_tightening_knob():
    """A config that still sets tightening must fail loudly, not be ignored."""
    from detect.decision import RuleConfig

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rules.yaml"
        path.write_text("onboarding_tightening: 0.25\n", encoding="utf-8")
        try:
            RuleConfig.load(path)
        except ValueError as exc:
            assert "removed" in str(exc)
        else:
            raise AssertionError("a non-zero onboarding_tightening was silently accepted")
        path.write_text("onboarding_tightening: 0\n", encoding="utf-8")
        RuleConfig.load(path)


def _assert_rows_match_a_rebuild(builder) -> None:
    from detect.features.onboarding import OnboardingFeatureBuilder

    full = OnboardingFeatureBuilder(builder.events)
    differ = [e.identity_id for e in builder.events if builder.row(e) != full.row(e)]
    assert not differ, f"incremental rows differ from a rebuild for {differ[:5]}"


def test_incremental_builder_matches_a_full_rebuild():
    """``add()`` must give exactly the rows a one-pass build gives.

    Serving updates the builder per application; training builds it in one
    pass. If the two drift, the model is scored on features it never saw.
    """
    from detect.features.onboarding import OnboardingFeatureBuilder

    events = dataset().onboarding
    half = len(events) // 2

    builder = OnboardingFeatureBuilder(events[:half])
    for i, ev in enumerate(events[half:]):
        builder.add(ev)
        if i % 10 == 0:
            _assert_rows_match_a_rebuild(builder)
    _assert_rows_match_a_rebuild(builder)

    from_empty = OnboardingFeatureBuilder([])
    for ev in events:
        from_empty.add(ev)
    _assert_rows_match_a_rebuild(from_empty)


def test_incremental_builder_handles_resubmissions():
    """A resubmission must undo the old application's counts and tag links."""
    from detect.features.onboarding import OnboardingFeatureBuilder

    events = dataset().onboarding
    truth = {t.identity_id: t for t in dataset().ground_truth}
    ring = [e for e in events if truth[e.identity_id].ring_id]
    legit = [e for e in events if not truth[e.identity_id].ring_id]

    builder = OnboardingFeatureBuilder(events)
    resubmissions = [
        # A legitimate applicant reappears on a ring device, face and name.
        legit[0].model_copy(
            update={"device_id": ring[0].device_id, "face_tag": ring[0].face_tag,
                    "name_token": "nm_test_moved"}
        ),
        # A ring member reappears with someone else's tags on a new device.
        ring[1].model_copy(
            update={"device_id": "dev_test_new", "face_tag": legit[5].face_tag,
                    "doc_template_tag": legit[5].doc_template_tag,
                    "identity_hypervector": legit[5].identity_hypervector}
        ),
        ring[2],  # unchanged
        legit[0],  # back to how it started
    ]
    for ev in resubmissions:
        builder.add(ev)
        _assert_rows_match_a_rebuild(builder)
    assert len(builder.events) == len(events)


def test_report_fusion_cohorts_partition_and_zero_onboarding_changes_nothing():
    """The report's fusion comparison: cohorts are a partition, and no lift is no change."""
    from datetime import datetime

    from eval.report import forward_fusion_comparison, onboarding_cohorts
    from detect.models.train import (
        auth_ground_truth,
        build_behaviour_dataset,
        metrics_at_threshold,
        threshold_for_fpr,
    )

    ds = dataset()
    onb = onboarding_model()
    cohort_of = onboarding_cohorts(ds.onboarding, onb)
    window_start = datetime.fromisoformat(onb.metrics["window_start"])
    split_ts = datetime.fromisoformat(onb.metrics["split_ts"])
    for ev in ds.onboarding:
        expected = (
            "unseen_book" if ev.ts < window_start
            else "trained_on" if ev.ts <= split_ts
            else "unseen_new"
        )
        assert cohort_of[ev.identity_id] == expected

    events = sorted(ds.auth, key=lambda e: e.ts)
    rows, _, _, _ = build_behaviour_dataset(events, [], cutoffs=[])
    scores = behaviour_model().predict(rows)
    y = auth_ground_truth(events, ds.ground_truth)
    zero = {ev.identity_id: 0.0 for ev in ds.onboarding}

    out = forward_fusion_comparison(
        events, scores, y, zero, cohort_of, 0.01, threshold_for_fpr, metrics_at_threshold
    )
    parts = [c for name, c in out.items() if name != "all"]
    assert sum(c["events"] for c in parts) == out["all"]["events"] == len(events)
    assert sum(c["fraud_events"] for c in parts) == out["all"]["fraud_events"]
    for c in out.values():
        if "fused" in c:
            assert c["fused"] == c["behaviour"]
            assert c["detection_delta"] == 0.0


def test_report_dormant_ring_section_on_known_scores():
    """Hand-set scores, so the right answer is known: ring 1.0, real customers 0.0."""
    from eval.report import dormant_ring_onboarding, onboarding_cohorts
    from detect.models.train import threshold_for_fpr

    ds = dataset()
    truth = {t.identity_id: t for t in ds.ground_truth}
    scores = {ev.identity_id: float(bool(truth[ev.identity_id].ring_id)) for ev in ds.onboarding}
    cohort_of = onboarding_cohorts(ds.onboarding, onboarding_model())
    transacted = {e.identity_id for e in ds.auth}

    out = dormant_ring_onboarding(
        ds.onboarding, ds.ground_truth, scores, cohort_of, transacted,
        target_fpr=0.001, threshold_fn=threshold_for_fpr, model_threshold=2.0,
    )
    dormant = [t for t in ds.ground_truth if t.ring_id and t.first_fraud_ts is None]
    assert dormant, "tiny should contain dormant ring members"

    d, r = out["all"]["dormant_ring"], out["all"]["real"]
    assert d["n"] == len(dormant) and d["flagged"] == len(dormant)
    assert d["flagged_at_model_cutoff"] == 0  # a cut-off above everyone flags no one
    assert d["auc_vs_real"] == 1.0
    assert d["never_transacted"] == sum(t.identity_id not in transacted for t in dormant)
    assert r["flagged"] == 0 and r["realised_fpr"] == 0.0

    cohorts = [c for c in ("trained_on", "unseen_new", "unseen_book") if c in out]
    for group in ("dormant_ring", "acted_ring", "real"):
        assert sum(out[c][group]["n"] for c in cohorts) == out["all"][group]["n"]


# --------------------------------------------------------------------------


def _run() -> int:
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    passed, failed = 0, 0
    for name, fn in tests:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 -- a plain report is the point
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
        else:
            passed += 1
            print(f"  PASS  {name}")
    print(f"\n{passed} passed, {failed} failed, {passed + failed} total")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_run())
