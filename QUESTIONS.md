# Questions for David

Compiled during data cleaning (May 2023 field campaign). Bring to next meeting.

---

## Blockers

**1. Per-frame timestamps missing for all dates except May 14**
In the density file, the `Daytime` column has a unique timestamp per frame on May 14 (frames ~2 min apart), but for all other dates the same timestamp is repeated across every frame in a session. We cannot compute actual session durations for May 15–26.
*Temporary fix applied: using start time of the next session as session end. Must be replaced.*
→ Are per-frame timestamps available elsewhere (e.g. video metadata, field notes)?

**2. `Recid3_` vs `Recid_` prefix in wave counts**
32 sessions use `Recid3_DD_SS` and 6 sessions (all May 25) use `Recid_DD_S` — without the `3`.
→ Does the `3` refer to team 3? Why are May 25 sessions recorded without it?

**3. Site name — `Little Bridge` vs `Small Bridge`**
The turbidity file has `Little Bridge` as a location but the density file has `Small Bridge` as a site name.
→ Are these the same location?

**4. `Big Bridge Downstream` — no matching density site**
The turbidity file has a `Big Bridge Downstream` location with no corresponding site in the density data.
→ Were density recordings made at Big Bridge Downstream? If not, should turbidity readings from this site be excluded?

**5. `recid3_18_06` is missing**
Sessions `recid3_18_05` and `recid3_18_07` exist on May 18 but `recid3_18_06` is absent from both density and wave counts.
→ Was session 6 on May 18 skipped, lost, or recorded under a different ID?

**6. Density rows without frame paths (157/274 rows)**
Many density rows have no `Json_file_name` — they have site and date but no recid. These sessions cannot currently be linked to wave counts.
→ Are these sessions with density data entered but frame annotation not yet completed? Will paths be added?

---

## Methods

**7. Density metrics aggregation per session**
Each session has 5–8 annotated frames with NND, body length, polarization etc. Currently averaged across all frames, but it is unclear if this is the right approach.
→ Should we use mean across all frames? Only `Done = True` frames? The frame closest in time to the stimulus?

**8. O2 sensor — single location or per site?**
The O2/temperature file has no site column. Readings are currently assigned to sessions by time window only, assuming a single sensor.
→ Was O2 measured at one fixed location throughout the campaign, or was the sensor moved between sites each day?

**9. Per-trial timestamps for wave counts**
All stimulus trials within a session share the session start time — no per-trial timestamps exist. This limits O2 and turbidity resolution to session level.
→ Are per-trial timestamps available from video metadata or field notes?

---

## Extra Data to Request

- Individual fish tracking data (body size variance per session)
- GPS coordinates per site
- Actual session end times or per-frame timestamps for May 15–26
- Waving characteristics: more than just wave counts
- Time effects on the wave counts incorporate in the analysis
- Site information with polarisation
