# Fault catalogue entry (catalogue/faults/<slug>.json)

One entry per swing fault the coaching corpus teaches. Every claim cites the moment it comes from.

```json
{
  "slug": "early_extension",
  "name": "Early extension",
  "aliases": ["standing up", "losing posture", "hips toward the ball"],
  "what_it_is": "<one or two plain sentences>",
  "shows_in": [{"view": "down_the_line|face_on", "positions": ["P5", "P6", "P7"]}],
  "checks": [{
    "view": "down_the_line|face_on",
    "positions": ["P1", "P7"],
    "line_or_measure": "<what the coach draws or measures, e.g. vertical butt line set at address>",
    "in_our_points": "<the same check in our keypoints/mask, e.g. rearmost mask x at hip height vs its P1 value, in hip widths>",
    "good": "<what good looks like, with any number a coach gives, verbatim>",
    "fault": "<what the fault looks like>",
    "measurable_from_one_phone": "yes|partly|no",
    "sources": [{"yt": "<youtube id>", "ksi": "<store item id>", "t": [12.0, 18.5]}]
  }],
  "why_it_matters": [{"text": "<effect on ball flight, contact, consistency or injury>", "sources": [...]}],
  "common_causes": [{"text": "...", "sources": [...]}],
  "drills": [{"name": "...", "how": "<one or two lines>", "fixes": "<which cause>", "sources": [...]}],
  "model_examples": [{"golfer": "<name>", "what_to_see": "...", "sources": [...]}],
  "fault_examples": [{"golfer": "<name or 'amateur'>", "what_to_see": "...", "sources": [...]}],
  "coaches_disagree": [{"point": "...", "sides": [{"says": "...", "sources": [...]}]}],
  "related": ["<other slugs: causes, look-alikes, compensations>"],
  "evidence": {"videos": 0, "channels": ["DomCaminitiGolf", "brycemooneygolf", "AthleticMotionGolf"], "confidence": "high|medium|low"}
}
```

Rules
- Only write what a source shows or says. A field with no source stays empty.
- `t` is seconds in the store's copy of the video (the same as YouTube for these uploads).
- Confidence: high when two or more channels agree on the check, medium for one channel with a clear demonstration, low for passing mentions.
- Not every tour pro is a model. Put a pro under `model_examples` only when a coach presents that move as one to copy.
- Keep each string short and plain. Name things the way coaches do and list other names under `aliases`.
