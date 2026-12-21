import os, sys
import uvicorn
if __name__=="__main__":
    if sys.version_info[:2] not in ((3,12),(3,13),(3,14)):
        raise RuntimeError(f"NEXTGEN AI requires Python 3.12-3.14; detected {sys.version.split()[0]}. Install a supported interpreter and recreate .venv.")
    uvicorn.run("nextgen.app:app",host=os.getenv("NEXTGEN_HOST","127.0.0.1"),port=int(os.getenv("PORT","8000")),workers=1)
