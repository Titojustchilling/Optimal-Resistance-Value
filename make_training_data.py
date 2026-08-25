import csv
import random
# target resistance is one-hot encoded with 4 digits
# XX.XX ohm, 40 inputs

# each output resistor is one-hot encoded for 13 options (0/infinity ohm, 1.0 ohm, 1.5 ohm, 2.2 ohm, 3.3 ohm, 4.7 ohm, 6.8 ohm, and 10 ohm)
# totaling 78 outputs
def get_one_hot(value, size):
    output = [0] * size
    output[value] = 1
    return output

def make_training_sample(line):
    #line = [float(i) for i in line] # make em numbers

    rs1 = get_one_hot(int(line[0]), 13)
    rs2 = get_one_hot(int(line[1]), 13)
    rs3 = get_one_hot(int(line[2]), 13)
    rp1 = get_one_hot(int(line[3]), 13)
    rp2 = get_one_hot(int(line[4]), 13)
    rp3 = get_one_hot(int(line[5]), 13)
    req = line[6]

    req1 = get_one_hot(int(100 * req) // 1000 % 10, 10)
    req2 = get_one_hot(int(100 * req) // 100 % 10, 10)
    req3 = get_one_hot(int(100 * req) // 10 % 10, 10)
    req4 = get_one_hot(int(100 * req) % 10, 10)

    training_output = rs1 + rs2 + rs3 + rp1 + rp2 + rp3
    training_input = req1 + req2 + req3 + req4
    #print(training_input, training_output)
    return (training_input, training_output)


import csv

rs_values = (0.0, 1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 4.7, 5.6, 6.8, 8.2, 10)
rp_values = (1e10, 1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 4.7, 5.6, 6.8, 8.2, 10)

data = []
reqs = []
tol = 0.04

for rs1 in range(0,len(rs_values)):
    for rs2 in range(0, rs1+1):
        for rs3 in range(0, rs2+1):
            for rp1 in range(0,len(rp_values)):
                for rp2 in range(0,rp1+1):
                    for rp3 in range(0,rp2+1):
                        req = rs_values[rs1] + rs_values[rs2] + rs_values[rs3] + 1/(1/rp_values[rp1] + 1/rp_values[rp2] + 1/rp_values[rp3])
                        if req <= 0.001 or req > 1000: # ignore disconnected or shorted combinations
                            continue
                        # ignore combinations outide the 1 - 10 range we are looking for
                        if req < 1 or req > 10:
                            continue

                        req = round(req, 3)
                        reqs.append(req)
                        for i in range(8):
                            row = [rs1, rs2, rs3, rp1, rp2, rp3, req * (1 + tol * (1 - 2 *random.random()))]
                            data.append(row)

reqs = sorted(list(set(reqs)))[100:]
for req in reqs:
    print(req)

random.shuffle(data) # randomize the order
training_data = []

for line in data:
    #print(line)
    training_pair = make_training_sample(line)

    training_data.append(training_pair)

# training_data now contains the full training data, one-hot encoded for the model
# export to training_data csv

with open('training_inputs.csv', 'w', newline='') as f1, \
     open('training_outputs.csv', 'w', newline='') as f2:
    
    writer1 = csv.writer(f1)
    writer2 = csv.writer(f2)
    
    for first, second in training_data:
        writer1.writerow(first)
        writer2.writerow(second)