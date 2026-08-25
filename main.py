import csv

rs_values = (0.0, 1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 4.7, 5.6, 6.8, 8.2, 10)
rp_values = (999999, 1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 4.7, 5.6, 6.8, 8.2, 10)

data = []

for rs1 in range(0,len(rs_values)):
    for rs2 in range(0, rs1+1):
        for rs3 in range(0, rs2+1):
            for rp1 in range(0,len(rp_values)):
                for rp2 in range(0,rp1+1):
                    for rp3 in range(0,rp2+1):
                        req = rs_values[rs1] + rs_values[rs2] + rs_values[rs3] + 1/(1/rp_values[rp1] + 1/rp_values[rp2] + 1/rp_values[rp3])
                        if req <= 0.001 or req > 1000: # ignore disconnected or shorted combinations
                            continue

                        row = {}
                        row['rs1'] = rs1
                        row['rs2'] = rs2
                        row['rs3'] = rs3
                        row['rp1'] = rp1
                        row['rp2'] = rp2
                        row['rp3'] = rp3
                        row['req'] = req
                        data.append(row)

with open("training_data.csv", 'w', newline='') as csvfile:
    field_names = ['rs1', 'rs2', 'rs3', 'rp1', 'rp2', 'rp3', 'req']
    writer = csv.DictWriter(csvfile, fieldnames=field_names)
    writer.writeheader()
    writer.writerows(data)