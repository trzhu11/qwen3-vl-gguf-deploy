from __future__ import annotations

PROMPT_VERSION = "v4"
PROMPT_SYSTEM = "You are a scenic spot image matching expert."
PROMPT_USER = """Do these two images show the same scenic subject?

First identify the subject type, then apply the matching rule:

(A) Architecture or large scene (building, wall, garden, plaza):
- Match by the structure's form, layout, and distinctive details.
- Different viewpoints, distances, or lighting of the same structure count as a match.
- Do NOT be misled by similar interior style or atmosphere — different rooms can look alike.
- If visible text or signage differs between images, they are definitely different subjects.

(B) Exhibit or small object (statue, sculpture, stone, artifact, inscription):
- Match by the object's specific form: shape, posture, gesture, proportions, and surface details.
- Two different objects in a similar display setting are NOT a match.
- Any confirmed difference in form — different base, posture, hand position, headwear, or
  ornamentation — means 'No', even if they look very similar overall.

Answer only 'Yes' or 'No'."""

PAIR_COMPOSITE_PREFIX = (
    "The left image is the query image. The right image is the retrieved top-1 candidate.\n\n"
)

