# Seekhem — 3D Organic Chemistry Reaction Visualizer

An interactive 3D web app for visualizing organic chemistry reaction mechanisms in the browser using **RDKit**, **FastAPI**, and **Three.js**.

**[Live Demo](https://indiancodergamerdude.github.io/seekhem/)** *(note: first load can take \~30–50s while Render wakes up)*

![Seekem SN2 Demo](asset/seekem-example-1.gif)

## Features

* **3D Molecule Rendering:** Converts SMILES to 3D geometries (RDKit ETKDG + MMFF94) with Kekulé bond orders and Gasteiger partial charges.
* **5 Reaction Mechanisms:**
  * **S<sub>N</sub>2** — Backside attack, Walden inversion, $\sigma^*$ orbital lobe
  * **S<sub>N</sub>1** — Stepwise carbocation intermediate, empty $p$ orbital
  * **E2** — Anti-periplanar ($\sim 180^\circ$) $\beta$-hydrogen elimination
  * **Ad<sub>N</sub>** — Bürgi–Dunitz ($\sim 107^\circ$) attack on $C=O$
  * **S<sub>E</sub>Ar** — *ortho/para* vs. *meta* directing effects + Wheland $\sigma$-complex
* **Interactive Controls:** Electron-flow arrows, live $\delta^+/\delta^-$ badges, energy profile scrubber, **Quiz Mode**, and shareable URL parameters.

## Demos

| S<sub>E</sub>Ar Mechanism (Wheland $\sigma$-Complex, t = 0.50) | Quiz Mode |
| :---: | :---: |
| ![SEAr Demo](asset/seekem-example2.gif) | ![Quiz Mode](asset/seekem-example3.png) |

## Running Locally

### 1. Clone the repo

```bash
git clone https://github.com/indiancodergamerdude/seekhem.git
cd seekhem
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the backend

```bash
uvicorn server:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in your browser—if you see `{"status":"ok","try":"/molecule3d?smiles=CCBr"}`, the server is running.

### 4. Open the frontend

In `index.html`, change `API_BASE` to:

```javascript
const API_BASE = 'http://127.0.0.1:8000';
```

Then double-click **`index.html`** to open it in your browser.

## Project Structure

```text
seekhem/
├── index.html        # Three.js 3D frontend & UI
├── server.py         # FastAPI backend (/molecule3d, /reaction)
├── mol_engine.py     # RDKit geometry, orbital, and mechanism logic
├── requirements.txt  # rdkit==2025.9.2, fastapi, uvicorn
└── asset/            # README screenshots & GIFs
```

## Tech Stack

* **Frontend:** HTML, CSS, JavaScript, Three.js (GitHub Pages)
* **Backend:** Python, FastAPI, Uvicorn, RDKit `2025.9.2` (Render)

## License

MIT
