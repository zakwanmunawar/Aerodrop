AERODROP GCS REFACTOR
====================

Files
-----
aerodrop_sim.py  Replacement Streamlit Ground Control Station.
simulation.html   Cleaner full-screen wrapper for the local Streamlit app.

Install / run (from the AeroDrop-Simulation project folder)
-----------------------------------------------------------
1. Back up your current files:
   copy aerodrop_sim.py aerodrop_sim_backup.py
   copy simulation.html simulation_backup.html

2. Replace the old files with the supplied files.

3. Confirm these assets remain in the same project folder:
   best.onnx
   marker.png
   aerodrop_blackbox.db  (created automatically if it does not exist)

4. Activate your existing virtual environment, then run:
   streamlit run aerodrop_sim.py

5. Open simulation.html in your browser, or open:
   http://localhost:8501

Dashboard layout
----------------
01 · Mission overview
   Explains the route, three flight phases, and runs the 42-step corridor demo.
02 · Optical guidance
   Replays an uploaded video and shows detection / consecutive-frame status.
03 · Blackbox audit
   Displays recent SQLite records and allows a CSV export.

Important implementation notes
------------------------------
- The application is a software simulation and offline video-analysis tool.
- It does not connect to Pixhawk, MAVLink, an aircraft, or a physical servo.
- Corridor values are illustrative simulation telemetry, not live measurements.
- Video replay has no GPS or altitude context; it tests detection and frame stability only.
- The FSM requires five consecutive centered frames. A missed or off-centre frame resets the counter.
- Video replay records leave latitude, longitude, and altitude blank rather than inventing telemetry.
- The original marker.png is retained as the computer-vision target. It is separate from company branding.

Validation
----------
The Python file passed a syntax compilation check. A full Streamlit + ONNX runtime
execution was not possible in the build environment because Streamlit, Ultralytics,
and the best.onnx model were not available there. Run it inside your existing
Windows virtual environment and verify the model loads before the review demo.
