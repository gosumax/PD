# Golden hand sequence corpus

`corpus.json` is domain truth, not a snapshot of the current parser. Its
`golden-sequence-v1` cases keep three layers separate:

- `source`: visible observations, including repeated visibility and chunk membership;
- `expected_events`: one real occurrence per event, with event-level and field-level provenance;
- `expected_hands`: ordered hand epochs, participants, cards, payouts, and ambiguity.

The stable join keys are `observation_id`, `occurrence_id`, `event_id`, and
`hand_ref`. Repeated observations share an occurrence. Identical text in another
hand uses a new occurrence. `field_truth` and `derivations` prevent inferred
actors or forced bets from being presented as OCR-confirmed values.

`old_pipeline_baseline.json` is deliberately separate from truth. It records
what the old implementation currently passes, fails, cannot represent, or has
not yet been wired to this synthetic harness. Known failures remain explicit
without making the ordinary pytest run fail unexpectedly.

`real_video_manifest.json` is only a capture plan. No video or external API is
required to run this corpus.
