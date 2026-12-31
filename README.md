# running4ever

Compare running gait events estimated from motion capture with a treadmill force reference. The project includes position and rule-based detectors, a neural network implemented in NumPy, participant-level evaluation and a Streamlit dashboard for inspecting individual contacts.

The separate RGB demonstration uses MediaPipe and OpenCV. Its video has no paired force signal, so the marker study cannot establish camera accuracy.

## Quick start

Use 64-bit Python 3.13 on Windows. In PowerShell, start from the repository root.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/acquire.py --sample
.\.venv\Scripts\python.exe main.py sample
```

The sample checks one recording. Some integration tests skip until their data or model files are present.

## Build the study and open the dashboard

This source checkout excludes recordings, trained weights, saved results and local review materials. The following commands download the public study data, check it, train and evaluate the estimators, then launch the dashboard on [localhost](http://127.0.0.1:8501).

```powershell
.\.venv\Scripts\python.exe scripts/acquire.py
.\.venv\Scripts\python.exe scripts/check_c3d.py
.\.venv\Scripts\python.exe main.py run
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.address 127.0.0.1 --server.port 8501
```

Choose a contact in the force trace, timeline or event table. Press Enter to zoom into the selected step. Use the arrow keys to move between steps and Ctrl+K to search trials or change views.

After the full study, run `main.py report` with the virtual environment's Python to build a results summary. PDF rendering uses Chrome, Edge or Playwright Chromium. The full manuscript, presentation guides and screenshots stay with the local project. The Documentation view and author review scripts expect those local materials.

## Source guide

- [Study configuration](configs/study.json) and [experiment driver](experiments/run.py)
- [Force references](src/biomechanics/force.py), [movement features](src/biomechanics/movement.py) and [event matching](src/evaluation/matching.py)
- [Neural network](src/models/network.py) and [network tests](tests/test_network.py)
- [Video pipeline](src/vision/) and [interactive dashboard](dashboard/)

## Data and attribution

The study uses [Fukuchi et al., version 5](https://doi.org/10.6084/m9.figshare.4543435.v5). The optional video example uses [Arellano et al., S1 Video](https://doi.org/10.1371/journal.pone.0115637.s003). Both sources use [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain attribution and identify changes when sharing derivatives.

OpenAI Codex assisted with software implementation, tests, analysis and writing. This project is for research and education.
