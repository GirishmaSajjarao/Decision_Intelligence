import os
import uvicorn
if __name__=="__main__":
    uvicorn.run("nextgen.app:app",host=os.getenv("NEXTGEN_HOST","127.0.0.1"),port=int(os.getenv("PORT","8000")),workers=1)
