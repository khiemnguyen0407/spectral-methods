import os
import torch
import matplotlib.pyplot as plt

# 1. Fix the Wayland/WSL2 issue inside the script
os.environ["QT_QPA_PLATFORM"] = "xcb"

# Use Double precision for spectral accuracy
dtype = torch.float64
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

plt.figure(figsize=(12, 10))

Nvec = 2**torch.arange(3, 13)
errors = []

for N_tensor in Nvec:
    N = N_tensor.item()
    h = 2 * torch.pi / N
    
    # 2. Ensure x and u are float64 to match the matrix D
    x = -torch.pi + torch.arange(1, N + 1, device=device, dtype=dtype) * h
    u = torch.exp(torch.sin(x))
    uprime_exact = torch.cos(x) * u
    
    # Construct 4th-order differentiation matrix
    col = torch.zeros(N, device=device, dtype=dtype)
    col[1] = 2/3
    col[2] = -1/12
    col[-2] = 1/12
    col[-1] = -2/3
    
    ii, jj = torch.meshgrid(torch.arange(N, device=device), 
                            torch.arange(N, device=device), indexing='ij')
    D = (1/h) * col[(ii - jj) % N]
    print(D)

    # Matrix-vector product
    diff = torch.matmul(D, u) - uprime_exact
    error = torch.linalg.norm(diff, ord=float('inf'))
    errors.append(error.item())

# --- Plotting Convergence ---
plt.subplot(2, 1, 2)
plt.loglog(Nvec.numpy(), errors, '.', markersize=15, label='PyTorch Error')
plt.loglog(Nvec.numpy(), Nvec.numpy()**(-4.0), '--', label='$N^{-4}$')
plt.grid(True)
plt.xlabel('N')
plt.ylabel('Error')
# 3. Use raw strings (r'') for LaTeX titles
plt.title(r'Convergence of 4th-order finite differences (PyTorch)')
plt.legend()

# --- Visualizing Function and Derivative ---
N_plot = 256
h_p = 2 * torch.pi / N_plot
x_p = -torch.pi + torch.arange(1, N_plot + 1, dtype=dtype) * h_p
u_p = torch.exp(torch.sin(x_p))
uprime_p = torch.cos(x_p) * u_p

plt.subplot(2, 2, 1)
plt.plot(x_p.numpy(), u_p.numpy(), 'k')
plt.title(r'$u = \exp(\sin(x))$')
plt.grid(True)

plt.subplot(2, 2, 2)
plt.plot(x_p.numpy(), uprime_p.numpy(), 'k')
plt.title(r'$u_x = \exp(\sin(x))\cos(x)$')
plt.grid(True)

plt.tight_layout()
plt.show()