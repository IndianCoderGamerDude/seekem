from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from mol_engine import build_3d_molecule, build_reaction

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"status": "ok", "try": "/molecule3d?smiles=CCBr"}


@app.get("/molecule3d")
def get_molecule_3d(smiles: str):
    try:
        return build_3d_molecule(smiles)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/reaction")
def get_reaction(type: str = "sn2", smiles: str = "CCBr", reagent: str = "[OH-]"):
    try:
        return build_reaction(type, smiles, reagent)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
