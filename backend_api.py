from fastapi import FastAPI,Request
from fastapi.middleware.cors import CORSMiddleware
from backend_rag import chain

app = FastAPI()



@app.post("/api/law/query")
async def response(request:Request):
    data = await request.json()
    input_problem = data.get("problem")

    response = chain.invoke({"input": input_problem})

    return {"response" : response}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app,port=8000)