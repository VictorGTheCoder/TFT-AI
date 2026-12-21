# Set 19 full-game learner: native readiness checkpoint

Source audit, not an assertion that full-game training is available.
Keep AI formation experiments independent of the native implementation.
Simulator issues #698 (native/Python match parity), #699 (lifetime safety),
#700 (installed bridge validation), and #291 (eight-seat adapter) are
the existing implementation and acceptance boundaries.

## Concrete reusable native code

- AuthoredFullGameProfile::fromJson and start in src/full_game/FullGameProfile.cpp
  already own explicit profile admission, pool, shop, item, augment, progression,
  encounter and combat suppliers. The Set 19 authored integration policy
  declares eight players. It remains provisional, not verified live-game rules.
- FullGameEnvironment::reset in src/environment/FullGameEnvironment.cpp
  still accepts only Set 18/18.3b. Its internal Session constructs the historical
  FullGameProfile, activates the historical item profile and assumes that
  composition.
- The joint-decision capacity proof is pinned to a historical composition
  digest. Replacing the reset ruleset check alone cannot enable Set 19.
- The authored session exposes its controller and read-only pool, items and
  shops. Its checkpoint is a PostCombat-only persistence boundary, not a
  general planning-phase clone.
- MatchController::forkDecision in src/full_game/MatchJointDecision.cpp copies
  the controller and rebinds pool/shop/item/augment owners. Authored sessions
  additionally own progression and encounter resources. Audit lifetimes and
  staged mutation ownership before extending that fork path; do not simply
  copy raw pointers into a newly owned session.
- Existing joint inputs support compact game actions, native choice offer
  IDs and closed-seat wait. Audit mandatory progression decisions and member
  choices against that candidate schema. Do not silently encode a required
  choice as an unrelated action or skip it.

## Minimal producer work order

1. Assemble a hash-pinned eight-player authored profile with the existing
   native admission compiler; record resource hashes, content scope and
   explicit provisional consent. Preserve the historical path.
2. Add a native environment owner/adapter for that authored session. Reuse
   MatchController, existing canonical actions and native progression.
   Exercise reset, legal actions, shop/economy planning and native combat
   without surrogate outcomes or hidden rewards.
3. Re-establish atomic staged joint steps and private observations. Audit
   mandatory choices and prove observation and candidate capacity from the
   selected profile. Reject unsupported configurations; do not drop fields
   or silently pass.
4. Complete native/Python replay parity and eight-seat terminal placement
   tests, including invalid actions, lifetimes, elimination, truncation,
   shared pool conservation and progression ownership. Existing issue
   contracts remain the acceptance criteria.
5. Publish and validate the native artifact. Advance the AI engine lock only
   after artifact provenance and installed-runtime review. Preserve old
   experiment results and runtime identities.

Only then connect the league schedule and strategic policy to a supported
eight-seat runner. First use scripted legal opponents and deterministic
replay; fit strategic policies on native placement feedback after that.
This note changes no simulator code, engine lock or full-game capability.

Source audit: TFT-Simulator staging commit ae77d4ca87c170de07c169403b1061897189a387 (2026-12-21).
