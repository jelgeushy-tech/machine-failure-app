import streamlit as st, pandas as pd, numpy as np, joblib, shap
import matplotlib.pyplot as plt
import features  # required so joblib can find add_features

st.set_page_config(page_title="Machine Failure Early Warning")

@st.cache_resource
def load():
    return joblib.load("model.joblib")
pipe = load()

st.title("Machine Failure Early Warning")
st.caption("Decision-support prototype trained on synthetic data (UCI AI4I 2020). "
           "The score is a risk score, NOT a calibrated probability.")

c1, c2 = st.columns(2)
mtype = c1.selectbox("Product quality type", ["L", "M", "H"])
air   = c1.number_input("Air temperature [K]", 290.0, 310.0, value=None, step=0.1)
proc  = c1.number_input("Process temperature [K]", 300.0, 320.0, value=None, step=0.1)
rpm   = c2.number_input("Rotational speed [rpm]", 1000, 3000, value=None, step=10)
torq  = c2.number_input("Torque [Nm]", 0.0, 100.0, value=None, step=0.1)
wear  = c2.number_input("Tool wear [min]", 0, 300, value=None, step=1)

if st.button("Predict"):
    vals = {"air_temp":air, "process_temp":proc, "rot_speed":rpm, "torque":torq, "tool_wear":wear}
    missing = [k for k, v in vals.items() if v is None]
    if missing:
        st.error(f"Please fill in: {', '.join(missing)}")
    elif proc <= air:
        st.error("Process temperature must be higher than air temperature.")
    else:
        try:
            row = pd.DataFrame([{"type": mtype, **vals}])
            score = float(pipe.predict_proba(row)[0, 1])
            st.metric("Failure risk score", f"{score:.2f}")
            if score >= 0.5: st.error("HIGH warning: inspect this machine.")
            else: st.success("Low warning.")

            st.subheader("Why this score?")
            model = pipe.named_steps["model"]
            Xt = pipe[:-1].transform(row)
            names = pipe.named_steps["prep"].get_feature_names_out()
            sv = shap.TreeExplainer(model).shap_values(Xt)
            if isinstance(sv, list): sv = sv[1]
            elif sv.ndim == 3: sv = sv[:, :, 1]
            s = pd.Series(sv[0], index=names).sort_values()
            fig, ax = plt.subplots()
            s.plot(kind="barh", color=["#d9534f" if v > 0 else "#5b9bd5" for v in s], ax=ax)
            ax.set_xlabel("Effect on risk (red = increases, blue = decreases)")
            st.pyplot(fig)
        except Exception as e:
            st.error(f"Could not compute prediction: {e}")