import pandas as pd 
from sklearn.linear_model import LinearRegression 
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel


app = FastAPI()


logMod = LinearRegression()


def trainModel():
    global old_data, npData, X,y,size

    old_data = pd.read_csv("old_data.csv") #This goat remove the attri 
    npData = np.array(old_data)

    X = npData[:, :-1]
    y = npData[:, -1]


    logMod.fit(X,y)

    size = len(npData) 


trainModel()
# y_pred = logMod.predict(X)

# fig = plt.figure()
# ax = fig.add_subplot(111, projection='3d')


class PredictReq(BaseModel):
    predict: list[float]

class actualDataFromTheCustomer(BaseModel):
    delivery_type : float
    latlog_dis : float
    eta_minutes :float


@app.post("/estimated-time-delivery") # send jea json accept jea json 
def estimated_time_delivery(data :PredictReq):
   
    predict = np.array(data.predict).reshape(1,-1) # List of value from the list type to    

    if size < 950: # Will have no if statement here when it's developed 

        deliveryType = predict[0][0] # when i do the reshape the array will become only 1 row
        latlongdis = predict[0][1]

        if deliveryType == 1:
            w_car = 1 
            x = w_car * latlongdis 
            return {"prediction": x.tolist()} 
        elif deliveryType == 2:
            w_motor = 0.5
            x =  w_motor * latlongdis 
            return {"prediction": x.tolist()} 

    #This change the shape to a array like =
    x = logMod.predict(predict) 
    print(x)
    return {"prediction": x.tolist()} 

@app.post("/actual-data") # confirm with the customer 
def confirm_data_from_customer(data :actualDataFromTheCustomer):
    newRow = pd.DataFrame(
            [{
                "delivery_type" : data.delivery_type,
                "latlog_dis" : data.latlog_dis,
                "eta_minutes" : data.eta_minutes
                }]
            )

    newRow.to_csv("new_data.csv",mode = 'a' ,header = False, index = False)
    return {"message": "new data is added to new_data.csv"}


             
@app.post("/train-model")
def train_model_with_new_data():
    new_data = pd.read_csv("new_data.csv")

    combine = pd.concat([old_data, new_data], ignore_index = True)

    combine.to_csv("old_data.csv", index = False)

    new_data = new_data.iloc[0:0] # illoc make it so that it is reseted 

    new_data.to_csv("new_data.csv", index = False)

    trainModel()
    return {"message": "model retrained with new data"}
     
    
# My honest take for your app: 
# 	•	under 100 → only demo/testing
# 	•	around 300 → acceptable small prototype
# 	•	around 500–1000 → good enough to show a working first model








