from tensorflow import keras
import numpy as np
import random
import matplotlib.pyplot as plt

model = keras.models.load_model("model_test2.h5")



def get_one_hot(value, size):
    output = [0] * size
    output[value] = 1
    return output

def make_model_input(reqs):
    model_inputs = []
    for req in reqs:
        req1 = get_one_hot(int(100 * req) // 1000 % 10, 10)
        req2 = get_one_hot(int(100 * req) // 100 % 10, 10)
        req3 = get_one_hot(int(100 * req) // 10 % 10, 10)
        req4 = get_one_hot(int(100 * req) % 10, 10)
        model_input = req1 + req2 + req3 + req4
        model_inputs.append(model_input)
        #print(training_input, training_output)
        
    nparray = np.array(model_inputs)
    print(nparray.shape)
    print(nparray)
    return nparray 

def get_error(a, b):
  return 100 * abs(a - b) / a

# req = float(input("enter a desired resistance between 0.01-99: "))
outputs = []
errors = []

reqs = [random.randint(100,1000) / 100 for i in range(10000)]
model_input = make_model_input(reqs)
preds = np.array(model.predict(model_input))  # list of 6 arrays (each 13 probs)
preds = np.transpose(preds, (1, 0, 2))

for i, pred in enumerate(preds):
    # correct input req 
    req = reqs[i]

    # Convert to class indices
    classes = [np.argmax(p, axis=0) for p in pred]

    # (0/infinity ohm, 1.0 ohm, 1.5 ohm, 2.2 ohm, 3.3 ohm, 4.7 ohm, 6.8 ohm, and 10 ohm)
    rs_values = (0.0, 1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 4.7, 5.6, 6.8, 8.2, 10)
    rp_values = (1e15, 1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 4.7, 5.6, 6.8, 8.2, 10.0)


    rs1 = rs_values[int(classes[0])]
    rs2 = rs_values[int(classes[1])]
    rs3 = rs_values[int(classes[2])]

    rp1 = rp_values[int(classes[3])]
    rp2 = rp_values[int(classes[4])]
    rp3 = rp_values[int(classes[5])]

    #print(classes)
    #print(rs1, rs2, rs3, rp1, rp2, rp3)
    req_pred = rs1 + rs2 + rs3 + 1/(1/rp1 + 1/rp2 + 1/rp3)

    outputs.append(f'Expected: {req:6.3f} ohms; Model: {req_pred:6.3f} ohms ({get_error(req,req_pred):6.2f}%) ({rs1} + {rs2} + {rs3} + ({rp1} | {rp2} | {rp3}))')
    errors.append(get_error(req,req_pred))
    #print(req_pred)

#errors = [error for error in errors if error < 1000]

plt.figure()
plt.hist(errors, range=(0,100),bins=200)
plt.xlabel('Error (%)')
plt.ylabel('Test Count')
plt.legend()
plt.title('Model Error on Random Training Samples')
plt.show()

for i in outputs:
    print(i)

print(f'Median error {errors[len(errors)//2]:.4f}%')