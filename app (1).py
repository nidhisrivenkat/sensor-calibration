# =========================================================
#  Engineering Sensor Calibration and Data Fitting
#  Numerical method: least squares regression
#  Run with:  streamlit run app.py
# =========================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st


# =========================================================
# PART 1: NUMERICAL METHODS (written by us, no black boxes)
# =========================================================

def gauss_solve(A, b):
    """Solve A a = b by Gaussian elimination with partial pivoting."""
    A = A.astype(float).copy()
    b = b.astype(float).copy()
    n = len(b)

    # Forward elimination: make A upper triangular
    for k in range(n - 1):
        p = k + np.argmax(abs(A[k:, k]))        # pivot = largest value in column k
        A[[k, p]] = A[[p, k]]                   # swap rows k and p
        b[[k, p]] = b[[p, k]]
        for i in range(k + 1, n):
            factor = A[i, k] / A[k, k]
            A[i, k:] = A[i, k:] - factor * A[k, k:]
            b[i] = b[i] - factor * b[k]

    # Back substitution: solve from the last row upwards
    a = np.zeros(n)
    for i in range(n - 1, -1, -1):
        a[i] = (b[i] - A[i, i + 1:] @ a[i + 1:]) / A[i, i]
    return a


def fit_polynomial(x, y, degree):
    """Least squares fit of y = c0 + c1 z + ... + cm z^m, with z = (x - mean)/std.
    Scaling x to z keeps the normal equations well-conditioned."""
    mean, std = x.mean(), x.std()
    z = (x - mean) / std
    Z = np.vander(z, degree + 1, increasing=True)   # columns: 1, z, z^2, ...
    c = gauss_solve(Z.T @ Z, Z.T @ y)               # normal equations
    return c, mean, std


def predict_polynomial(fit, x):
    c, mean, std = fit
    z = (x - mean) / std
    return sum(c[k] * z**k for k in range(len(c)))


def coefficients_in_x(fit):
    """Convert coefficients from z back to x, so y = a0 + a1 x + a2 x^2 + ..."""
    c, mean, std = fit
    p = np.poly1d([0.0])
    for k in range(len(c)):
        p = p + c[k] * np.poly1d([1 / std, -mean / std]) ** k   # c_k * z^k
    a = np.zeros(len(c))
    a[:len(p.coeffs)] = p.coeffs[::-1]                          # lowest power first
    return a


def fit_exponential(x, y):
    """y = A e^(Bx)  ->  ln y = ln A + B x, which is a straight line."""
    line = fit_polynomial(x, np.log(y), 1)
    a = coefficients_in_x(line)
    A, B = np.exp(a[0]), a[1]
    return A, B


def goodness_of_fit(y, y_pred, n_params):
    residuals = y - y_pred
    n = len(y)
    SSE = np.sum(residuals**2)                 # sum of squared errors
    SST = np.sum((y - y.mean())**2)            # total variation of y
    R2 = 1 - SSE / SST
    R2_adj = 1 - (SSE / (n - n_params)) / (SST / (n - 1))   # penalises extra terms
    RMSE = np.sqrt(SSE / n)
    return residuals, SSE, R2, R2_adj, RMSE


def fit_model(name, x, y):
    """Fit one model. Returns the predict function, the equation text and no. of parameters."""
    if name == "Exponential":
        A, B = fit_exponential(x, y)
        return (lambda xx: A * np.exp(B * xx)), f"y = {A:.5g} · e^({B:.5g} x)", 2
    degree = 1 if name == "Linear" else int(name.split()[-1])
    fit = fit_polynomial(x, y, degree)
    a = coefficients_in_x(fit)
    terms = [f"{a[0]:.5g}"] + [f"{a[k]:+.5g} x" + (f"^{k}" if k > 1 else "")
                               for k in range(1, len(a))]
    return (lambda xx: predict_polynomial(fit, xx)), "y = " + " ".join(terms), degree + 1


# =========================================================
# PART 2: EXAMPLE DATA (temperature, pressure, flow)
# =========================================================
EXAMPLES = {
    "Thermocouple, Type K (temperature)": pd.DataFrame({
        "Voltage_mV": [-0.013, 2.026, 4.098, 6.136, 8.113, 10.148, 12.209, 14.294, 16.382, 18.511, 20.634],
        "Temperature_C": [-0.2, 50.3, 99.8, 150.0, 200.3, 249.8, 300.0, 350.0, 400.0, 449.6, 500.0]}),
    "Thermistor, NTC (temperature)": pd.DataFrame({
        "Temperature_C": [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100],
        "Resistance_kOhm": [33.043, 20.754, 13.748, 8.824, 5.663, 3.759, 2.401, 1.522, 0.997, 0.648, 0.416]}),
    "Pressure transducer, 4-20 mA": pd.DataFrame({
        "Current_mA": [4.014, 5.599, 7.213, 8.829, 10.386, 12.004, 13.591, 15.203, 16.776, 18.388, 19.996],
        "Pressure_kPa": [0.7, 50.9, 98.9, 149.4, 200.5, 248.4, 299.6, 349.9, 401.0, 450.6, 499.7]}),
    "Turbine flow meter": pd.DataFrame({
        "Frequency_Hz": [12.49, 26.11, 40.95, 54.64, 69.37, 106.78, 143.99, 181.43, 218.56, 256.5, 293.82],
        "Flow_L_per_min": [2, 4, 6, 8, 10, 15, 20, 25, 30, 35, 40]}),
}


# =========================================================
# PART 3: THE WEB APP
# =========================================================
st.title("Sensor Calibration and Data Fitting")
st.caption("Least squares regression: linear, polynomial and exponential models")

# ---------- Step 1: Data ----------
st.header("1. Calibration data")
source = st.radio("Data source", ["Example data", "Upload my own CSV"])
if source == "Example data":
    data = EXAMPLES[st.selectbox("Choose a sensor", list(EXAMPLES))]
else:
    file = st.file_uploader("CSV with 2 columns: x = sensor reading, y = true value", type="csv")
    if file is None:
        st.stop()
    data = pd.read_csv(file)

data = data.iloc[:, :2].dropna()
x_name, y_name = data.columns[0], data.columns[1]
x = data[x_name].to_numpy(dtype=float)
y = data[y_name].to_numpy(dtype=float)
st.dataframe(data)

# ---------- Step 2: Fit a model ----------
st.header("2. Fit a regression model")
max_degree = min(6, len(x) - 2)
model_type = st.selectbox("Model", ["Linear", "Polynomial", "Exponential"])
if model_type == "Polynomial":
    model = f"Polynomial degree {st.slider('Degree', 2, max_degree, 2)}"
else:
    model = model_type

if model == "Exponential" and np.any(y <= 0):
    st.error("The exponential model needs all y values to be positive.")
    st.stop()

predict, equation, n_params = fit_model(model, x, y)
y_pred = predict(x)
residuals, SSE, R2, R2_adj, RMSE = goodness_of_fit(y, y_pred, n_params)

st.subheader("Calibration equation")
st.code(equation)

col1, col2, col3, col4 = st.columns(4)
col1.metric("R²", f"{R2:.5f}")
col2.metric("Adjusted R²", f"{R2_adj:.5f}")
col3.metric("SSE", f"{SSE:.4g}")
col4.metric("RMSE", f"{RMSE:.4g}")

# Plots: fitted curve and residuals
x_smooth = np.linspace(x.min(), x.max(), 300)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
ax1.scatter(x, y, label="Measured data")
ax1.plot(x_smooth, predict(x_smooth), "r", label=model)
ax1.set_xlabel(x_name); ax1.set_ylabel(y_name)
ax1.set_title("Calibration curve"); ax1.legend()
ax2.scatter(x, residuals, color="purple")
ax2.axhline(0, color="black")
ax2.set_xlabel(x_name); ax2.set_ylabel("Residual (y − ŷ)")
ax2.set_title("Residual plot (should look random)")
st.pyplot(fig)

st.subheader("Residuals")
st.dataframe(pd.DataFrame({x_name: x, "y measured": y, "y predicted": y_pred, "residual": residuals}))

# ---------- Step 3: Verification ----------
st.header("3. Verification against NumPy")
st.write("Our Gaussian-elimination solver is checked against numpy.polyfit (an independent library method).")
if model == "Exponential":
    B_np, lnA_np = np.polyfit(x, np.log(y), 1)
    y_check = np.exp(lnA_np) * np.exp(B_np * x)
else:
    y_check = np.polyval(np.polyfit(x, y, n_params - 1), x)
max_diff = np.max(abs(y_pred - y_check))
st.write(f"Largest difference between our fitted values and NumPy's: **{max_diff:.2e}**")
if max_diff < 1e-6 * np.max(abs(y)):
    st.success("Verified: both methods give the same fit.")
else:
    st.warning("The two methods differ. Check the data.")

# ---------- Step 4: Model comparison and overfitting ----------
st.header("4. Model comparison and overfitting")
st.write("Every 3rd point is hidden as a **test** point. Models are fitted on the remaining "
         "**training** points, then tested on points they have never seen.")

test = np.arange(len(x)) % 3 == 1
train = ~test
models = ["Linear"] + [f"Polynomial degree {d}" for d in range(2, max_degree + 1)]
if np.all(y > 0):
    models.append("Exponential")

rows = []
for m in models:
    pred_all, _, k = fit_model(m, x, y)
    _, _, r2, r2_adj, rmse = goodness_of_fit(y, pred_all(x), k)
    pred_train, _, _ = fit_model(m, x[train], y[train])
    train_rmse = np.sqrt(np.mean((y[train] - pred_train(x[train]))**2))
    test_rmse = np.sqrt(np.mean((y[test] - pred_train(x[test]))**2))
    rows.append([m, k, r2, r2_adj, rmse, train_rmse, test_rmse])

table = pd.DataFrame(rows, columns=["Model", "Parameters", "R²", "Adjusted R²",
                                    "RMSE (all data)", "Train RMSE", "Test RMSE"])
st.dataframe(table.style.format(precision=5))
best = table.loc[table["Test RMSE"].idxmin(), "Model"]
st.success(f"Best model on unseen test points: **{best}**")

# Overfitting plot: train vs test error for polynomial degree
poly = table[table["Model"] != "Exponential"]
fig2, ax = plt.subplots(figsize=(7, 4))
ax.plot(poly["Parameters"] - 1, poly["Train RMSE"], "o-", label="Training error")
ax.plot(poly["Parameters"] - 1, poly["Test RMSE"], "s-", label="Test error")
ax.set_xlabel("Polynomial degree"); ax.set_ylabel("RMSE")
ax.legend()
ax.set_title("Overfitting: training error keeps falling, test error rises")
st.pyplot(fig2)

# ---------- Step 5: Use the calibration ----------
st.header("5. Convert a new sensor reading")
new_x = st.number_input(f"New {x_name}", value=float(np.mean(x)))
st.success(f"Calibrated {y_name} = {float(predict(new_x)):.4f}   (using {model})")
