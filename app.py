from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import boto3
import json
from pydantic import BaseModel

# Initialize FastAPI
app = FastAPI()

# Allow frontend to call backend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # adjust for your frontend domain if needed
    allow_methods=["*"],
    allow_headers=["*"]
)

# SageMaker endpoint info
ENDPOINT_NAME = "chennai-land-rate-endpoint"
runtime = boto3.client("sagemaker-runtime", region_name="ap-south-1")

# Input validation
class LandData(BaseModel):
    Location: str
    Zone_Type: str
    Year: int
    Plot_Size_sqft: float
    Distance_to_CityCenter_km: float
    Road_Width_ft: float
    Annual_Growth_Percent: float

@app.post("/predict")
def predict(data: LandData):
    payload = [data.dict()]
    response = runtime.invoke_endpoint(
        EndpointName=ENDPOINT_NAME,
        ContentType="application/json",
        Body=json.dumps(payload)
    )
    result = json.loads(response['Body'].read().decode())
    return {"prediction": result["predictions"][0]}
