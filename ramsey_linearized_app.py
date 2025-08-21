# ramsey_linearized_app.py — Streamlit app: Linearized optimal path in the Ramsey model

import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

# ---------- Page setup ----------
st.set_page_config(page_title="Ramsey (Linearized) — Optimal Transition", layout="wide")
st.title("Ramsey Model — Linearized Optimal Transition Path")

# ---------- Sidebar: parameters ----------
st.sidebar.header("Parameters (baseline in Exercise 7.1)")
alpha = st.sidebar.slider("α (output elasticity of capital)", 0.100, 1.500, 1/3, step=0.001, format="%.3f")
delta = st.sidebar.slider("δ (depreciation rate)", 0.000, 0.200, 0.050, step=0.001, format="%.3f")
n     = st.sidebar.slider("n (population growth)", -0.020, 0.100, 0.010, step=0.001, format="%.3f")
rho   = st.sidebar.slider("ρ (time preference)", -0.020, 0.200, 0.020, step=0.001, format="%.3f")
theta = st.sidebar.slider("θ (inverse IES)", 0.100, 5.000, 2.000, step=0.001, format="%.3f")

st.sidebar.header("Initial conditions & horizon")
k0 = st.sidebar.number_input("k(0)", min_value=0.000, value=10.000, step=0.001, format="%.3f")
c0_user = st.sidebar.number_input("c(0)", min_value=0.000, value=1.000, step=0.001, format="%.3f")
T = st.sidebar.slider("Time horizon T", 50, 2200, 2200, step=1)
h = 1.0  # sampling step for plotting (kept at 1.0 to mirror spreadsheet)
t = np.arange(0.0, T + 1e-12, h)

# ---------- Building blocks ----------
def f(k):
    # Cobb–Douglas output per capita: y = k^alpha (guard against negatives)
    k_eff = np.maximum(k, 0.0)
    return k_eff**alpha

def fprime(k):
    # Marginal product of capital: alpha * k^(alpha-1) (guard at k<=0)
    k_eff = np.maximum(k, 0.0)
    return alpha * np.power(k_eff, alpha - 1.0, where=(k_eff>0), out=np.zeros_like(k_eff, dtype=float))

# ---------- Steady state (k*, c*) ----------
k_star = (alpha / (rho + delta))**(1.0 / (1.0 - alpha)) if (rho + delta) > 0 and alpha != 1.0 else np.nan
c_star = f(k_star) - (n + delta) * k_star if np.isfinite(k_star) else np.nan

# ---------- Linearization coefficients (d, lambdas) ----------
d = ((1 - alpha) * (rho + delta) * (rho + delta * (1 - alpha) - alpha * n)) / (alpha * theta)
disc = 0.25 * (rho - n)**2 + d  # discriminant for eigenvalues
if disc < 0:
    st.error("The discriminant for the linearization eigenvalues is negative; eigenvalues are complex under the chosen parameters.")
    st.stop()

lambda_p = 0.5 * (rho - n) + np.sqrt(disc)
lambda_n = 0.5 * (rho - n) - np.sqrt(disc)

# ---------- Stable-manifold c(0) implied by k(0) ----------
c0_stable = c_star + lambda_p * (k0 - k_star)

# Choose which c(0) to use in the path:
use_user_c0 = st.sidebar.checkbox("Use user-specified c(0) (off-stable path allowed)", value=False)
c0 = c0_user if use_user_c0 else c0_stable

# ---------- General linearized solution (allows off-stable initial c0) ----------
# Let x = [c - c*, k - k*]. Eigenvectors: V^n = [lambda_p, 1]^T, V^p = [lambda_n, 1]^T.
# Solve x(0) = A * V^n + B * V^p for A,B, then x(t) = A V^n e^{lambda_n t} + B V^p e^{lambda_p t}.
dk0 = k0 - k_star
dc0 = c0 - c_star
den = (lambda_p - lambda_n)

if den == 0:
    st.error("Eigenvalues coincide under the chosen parameters; the simple closed-form split is undefined.")
    st.stop()

A = (dc0 - lambda_n * dk0) / den
B = dk0 - A

exp_n = np.exp(lambda_n * t)
exp_p = np.exp(lambda_p * t)

k_path = k_star + A * exp_n + B * exp_p
c_path = c_star + A * lambda_p * exp_n + B * lambda_n * exp_p

# TVC diagnostic: TVC(t) = c(t)^(-theta) * k(t) * exp((n - rho) * t)
c_safe = np.maximum(c_path, 1e-300)
tvc = (c_safe ** (-theta)) * k_path * np.exp((n - rho) * t)

# ---------- Information block ----------
st.subheader("Steady state and linearization")
lambda_p_tag = "(unstable > 0)" if lambda_p > 0 else "(stable < 0)" if lambda_p < 0 else "(neutral = 0)"
lambda_n_tag = "(unstable > 0)" if lambda_n > 0 else "(stable < 0)" if lambda_n < 0 else "(neutral = 0)"

info_lines = [
    "Steady state:",
    f"  k* = {k_star:.6f}",
    f"  c* = {c_star:.6f}",
    "Linearization:",
    f"  d = {d:.6f}",
    f"  lambda_p = {lambda_p:.6f}  {lambda_p_tag}",
    f"  lambda_n = {lambda_n:.6f}  {lambda_n_tag}",
    f"  Implied c(0) on stable manifold = {c0_stable:.6f}",
]
st.code("\n".join(info_lines))

# Warnings for economic admissibility and TVC conditions
if c_star <= 0 or not np.isfinite(c_star):
    st.warning("Steady-state consumption c* is nonpositive or undefined under current parameters; the steady state is not economically admissible.")
if (rho - n) <= 0:
    st.warning("ρ − n ≤ 0: the transversality diagnostic will not decay to zero along convergent paths.")

# ---------- Plots ----------
# Top: k(t) and c(t) side-by-side
fig1, axs = plt.subplots(1, 2, figsize=(12, 4))
fig1.suptitle(f"Linearized paths around (k*, c*): k*={k_star:.6f}, c*={c_star:.6f}", y=0.98)

axs[0].plot(t, k_path, label="k(t)")
axs[0].axhline(k_star, ls="--", alpha=0.6, label="k*")
axs[0].set_title("Capital per capita k(t)")
axs[0].set_xlabel("t")
axs[0].legend()

axs[1].plot(t, c_path, label="c(t)")
axs[1].axhline(c_star, ls="--", alpha=0.6, label="c*")
axs[1].set_title("Consumption per capita c(t)")
axs[1].set_xlabel("t")
axs[1].legend()

st.pyplot(fig1, clear_figure=True)

# Bottom: TVC
fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.plot(t, tvc)
ax2.set_title("Transversality diagnostic: TVC(t) = c(t)^(-θ) · k(t) · exp((n − ρ) · t)")
ax2.set_xlabel("t")
st.pyplot(fig2, clear_figure=True)

# ---------- Notes ----------
with st.expander("Notes"):
    st.markdown(
        "- The linearized **stable-manifold** initial consumption implied by k(0) is shown above. "
        "You can optionally simulate an off-stable initial c(0) (checkbox in the sidebar); the general linearized solution then includes both eigenmodes.\n"
        "- The diagnostic TVC(t) should decay to zero for admissible optimal paths when ρ > n and c* > 0."
    )
