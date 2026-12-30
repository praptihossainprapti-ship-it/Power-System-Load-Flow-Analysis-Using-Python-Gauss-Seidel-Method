
import numpy as np

# ==========================================
# POWER SYSTEM LOAD FLOW ANALYSIS
# Gauss-Seidel Iterative Method
# ==========================================

# Base MVA
base_mva = 100.0

# Bus data:
# [Bus No, Bus Type, Voltage Mag, Voltage Angle,
#  P Generation, Q Generation, P Load, Q Load]
#
# Bus types:
# 1 = Slack
# 2 = PV
# 3 = PQ

bus_data = np.array([
    [1, 1, 1.06, 0.0,  0.0,  0.0,  0.0,  0.0],
    [2, 3, 1.00, 0.0,  0.0,  0.0, 20.0, 10.0],
    [3, 3, 1.00, 0.0,  0.0,  0.0, 45.0, 15.0]
], dtype=float)

# Line data:
# [From Bus, To Bus, Resistance, Reactance, Line Charging]
line_data = np.array([
    [1, 2, 0.02, 0.06, 0.03],
    [1, 3, 0.08, 0.24, 0.025],
    [2, 3, 0.06, 0.18, 0.02]
], dtype=float)

n_bus = len(bus_data)
tolerance = 1e-6
max_iterations = 100
acceleration = 1.0

# ==========================================
# BUILD Y-BUS MATRIX
# ==========================================

Ybus = np.zeros((n_bus, n_bus), dtype=complex)

for line in line_data:
    fb = int(line[0]) - 1
    tb = int(line[1]) - 1
    r, x, b = line[2], line[3], line[4]

    z = complex(r, x)
    y = 1 / z

    Ybus[fb, fb] += y + 1j * b / 2
    Ybus[tb, tb] += y + 1j * b / 2

    Ybus[fb, tb] -= y
    Ybus[tb, fb] -= y

print("Y-BUS MATRIX:")
print(Ybus)

# ==========================================
# INITIALIZE BUS VOLTAGES
# ==========================================

V = np.array([
    row[2] * np.exp(1j * np.radians(row[3]))
    for row in bus_data
], dtype=complex)

# Net scheduled power in per unit
P = (bus_data[:, 4] - bus_data[:, 6]) / base_mva
Q = (bus_data[:, 5] - bus_data[:, 7]) / base_mva

# ==========================================
# GAUSS-SEIDEL ITERATION
# ==========================================

for iteration in range(max_iterations):

    V_old = V.copy()

    for i in range(n_bus):

        bus_type = int(bus_data[i, 1])

        # Skip slack bus
        if bus_type == 1:
            continue

        sum_yv = sum(
            Ybus[i, j] * V[j]
            for j in range(n_bus) if j != i
        )

        if bus_type == 3:  # PQ BUS

            V_new = (
                (P[i] - 1j * Q[i]) / np.conj(V[i])
                - sum_yv
            ) / Ybus[i, i]

            V[i] += acceleration * (V_new - V[i])

        elif bus_type == 2:  # PV BUS

            Q[i] = -np.imag(
                np.conj(V[i]) *
                (Ybus[i, i] * V[i] + sum_yv)
            )

            V_new = (
                (P[i] - 1j * Q[i]) / np.conj(V[i])
                - sum_yv
            ) / Ybus[i, i]

            V_new = V_new / abs(V_new) * bus_data[i, 2]

            V[i] += acceleration * (V_new - V[i])

    error = np.max(np.abs(V - V_old))

    if error < tolerance:
        print(f"\nConverged in {iteration + 1} iterations")
        break

else:
    print("\nWarning: Solution did not converge.")

# ==========================================
# CALCULATE BUS POWER
# ==========================================

S = V * np.conj(Ybus @ V) * base_mva

print("\nBUS VOLTAGE RESULTS")
print("---------------------------------------------")
print("Bus | Voltage (pu) | Angle (degrees)")
print("---------------------------------------------")

for i in range(n_bus):
    print(
        f"{i+1:3d} | {abs(V[i]):12.5f} | "
        f"{np.degrees(np.angle(V[i])):14.5f}"
    )

# ==========================================
# GENERATION AND LOAD RESULTS
# ==========================================

print("\nBUS POWER RESULTS")
print("---------------------------------------------")
print("Bus | P (MW) | Q (MVAr)")
print("---------------------------------------------")

for i in range(n_bus):
    p_gen = S[i].real + bus_data[i, 6]
    q_gen = S[i].imag + bus_data[i, 7]

    print(
        f"{i+1:3d} | {p_gen:7.3f} | {q_gen:9.3f}"
    )

# ==========================================
# LINE POWER FLOW AND LOSSES
# ==========================================

total_loss = 0 + 0j

print("\nLINE POWER FLOW AND LOSSES")
print("--------------------------------------------------")
print("From | To | P Loss (MW) | Q Loss (MVAr)")
print("--------------------------------------------------")

for line in line_data:

    fb = int(line[0]) - 1
    tb = int(line[1]) - 1

    r, x, b = line[2], line[3], line[4]

    y = 1 / complex(r, x)

    I_from = (
        (V[fb] - V[tb]) * y
        + V[fb] * 1j * b / 2
    )

    I_to = (
        (V[tb] - V[fb]) * y
        + V[tb] * 1j * b / 2
    )

    S_from = V[fb] * np.conj(I_from) * base_mva
    S_to = V[tb] * np.conj(I_to) * base_mva

    loss = S_from + S_to
    total_loss += loss

    print(
        f"{fb+1:4d} | {tb+1:2d} | "
        f"{loss.real:11.4f} | {loss.imag:13.4f}"
    )

print("\nTOTAL SYSTEM LOSSES")
print(f"Active Power Loss: {total_loss.real:.4f} MW")
print(f"Reactive Power Loss: {total_loss.imag:.4f} MVAr")




