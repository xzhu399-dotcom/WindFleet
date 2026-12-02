# Five-minute demo: where the files are

- **Speaker notes (final, held-out numbers):** [`outputs/final_v1/DEMO_5_MIN.md`](outputs/final_v1/DEMO_5_MIN.md). They are generated from that run's CSVs by `make_presentation.py`. `outputs/final_v1/talk_numbers.json` traces each narrated number to its raw-log row.
- **Live demo:** double-click `launch_demo.cmd`, or open `outputs\final_v1\demo.html`. Fully offline.
- **Backup video:** `outputs\final_v1\demo_5min.mp4`. Silent, exactly 5:00, and on the same timeline as the notes.
- **Development pilot (seeds 0–7, β = 1):** [`outputs/pilot/DEMO_5_MIN_pilot.md`](outputs/pilot/DEMO_5_MIN_pilot.md) with `outputs/pilot/demo.html`. Do not present the pilot numbers as final results.

If methods or settings change, re-freeze the protocol (`run_final.py freeze --supersede "reason"`), rerun, and regenerate with `make_presentation.py --input outputs/final_v<N>`. The visuals, captions, notes and video then update together.
