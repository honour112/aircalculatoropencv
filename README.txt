AIR CALCULATOR 3.1 - POO TP L2IN | NKWAMBI HONOUR KEBLE
Windows 10/11 64 bits. Extract the entire ZIP; keep models/ and DLLs next to AirCalculator.exe. No internet or compiler required at runtime.

GESTURE MODE (default)
1. Start AirCalculator.exe. Sit in front of the camera with diffuse lighting.
2. Hold one hand upright, index finger raised, palm visible; move the index tip into a square on the camera grid.
3. Hold the index still on a square for 0.8 seconds to select it. The progress bar confirms selection. Lower your index or move to another square before selecting again.
4. P pauses/resumes. M switches to colour marker mode. For marker mode, place a brightly coloured marker on the central yellow square, press S and move the marker across the grid. M returns to intelligent hand mode.
5. CLEAR: open your hand with fingers extended, then move your whole palm left-right and back; this clears the result and the expression history. A stationary palm or single-direction movement does not clear. The C key/button also clears.
6. Mouse and keyboard are also available. Q or Escape exits.

TECHNICAL NOTES
OpenCV DNN runs the OpenCV Zoo MediaPipe palm and 21-landmark hand pose ONNX models on the CPU. The index tip is smoothed and the selection requires multiple consistent observations and a dwell period. A calibrated colour tracker is a fallback. Models from https://github.com/opencv/opencv_zoo (Apache-2.0; license bundled in models/). All images remain local. The camera and lighting must be tested on the presentation laptop.

TESTS: AirCalculator.exe --self-test and --model-test.
