"""Run with python -m streamlit run cellscope_gpu.py"""
import json
import time
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

def folds():
    data = load_breast_cancer()
    y = (data.target == 0).astype(int)
    for train, test in StratifiedKFold(5, shuffle=True, random_state=42).split(data.data, y):
        scaler = StandardScaler().fit(data.data[train])
        yield (scaler.transform(data.data[train]).astype('float32'), y[train],
               scaler.transform(data.data[test]).astype('float32'), test)

def stats(y, scores, threshold):
    tn, fp, fn, tp = confusion_matrix(y, scores >= threshold).ravel().tolist()
    return dict(TN=tn, FP=fp, FN=fn, TP=tp, sensitivity=tp/(tp+fn),
                specificity=tn/(tn+fp), accuracy=(tp+tn)/len(y),
                auc=float(roc_auc_score(y, scores)))

def baseline():
    scores = np.zeros(569)
    weights = []
    for x, y, z, idx in folds():
        model = LogisticRegression(max_iter=2000).fit(x, y)
        scores[idx] = model.predict_proba(z)[:,1]
        weights.append(abs(model.coef_[0]))
    return scores, np.mean(weights, axis=0)

def run(device):
    import torch
    from torch import nn
    scores = np.zeros(569)
    times = []
    def sync():
        if device == 'cuda':
            torch.cuda.synchronize()
    for fold, (x, y, z, idx) in enumerate(folds()):
        a = torch.from_numpy(x).to(device)
        b = torch.tensor(y, dtype=torch.float32, device=device)
        for trial in range(4):
            # Identical initial CPU weights for both devices and each repeat.
            torch.manual_seed(42 + fold)
            net = nn.Sequential(nn.Linear(30,32), nn.ReLU(), nn.Linear(32,16),
                                nn.ReLU(), nn.Linear(16,1)).to(device)
            opt = torch.optim.Adam(net.parameters(), lr=.005, foreach=False)
            loss_fn = nn.BCEWithLogitsLoss()
            sync()
            start = time.perf_counter()
            for _ in range(100):
                opt.zero_grad(set_to_none=True)
                loss = loss_fn(net(a).flatten(), b)
                loss.backward()
                opt.step()
            sync()
            elapsed = 1000*(time.perf_counter()-start)
            if trial:
                times.append(elapsed)
        with torch.no_grad():
            scores[idx] = net(torch.from_numpy(z).to(device)).flatten().sigmoid().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite model output")
    return scores, times

def main():
    import streamlit as st
    import torch
    import plotly.graph_objects as go
    st.set_page_config(page_title="CellScope | Compute lab", layout="wide")
    st.caption("CELLSCOPE   /   02     •     LAKSHYA CHAUHAN")
    st.title("Does a GPU help on a small dataset?")
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    st.write("569 samples · 30 features · 5 stratified folds · " + (gpu or "CPU only"))
    st.caption("Wisconsin Diagnostic Breast Cancer dataset • Educational benchmark only. No clinical validation.")
    if st.button("Run CPU + GPU benchmark" if gpu else "Run CPU only", type="primary"):
        st.session_state.pop("results",None)
        with st.spinner("Fitting logistic regression and training the CPU network…"):
            base, weights = baseline()
            results = {"Logistic regression":(base,[]), "CPU network":run("cpu")}
        if gpu:
            with st.spinner("Training on CUDA and measuring synchronized execution…"):
                try:
                    results["GPU network"] = run("cuda")
                except RuntimeError as error:
                    st.error(str(error))
        st.session_state.results = results, weights
    st.info("Each network uses 30 → 32 → 16 → 1 units and 100 full-batch Adam steps per fit. Small batches can favour the CPU.")
    if "results" not in st.session_state:
        return
    results, weights = st.session_state.results
    data = load_breast_cancer()
    y = (data.target == 0).astype(int)
    threshold = st.slider("Malignant score threshold", .01,.99,.50,.01)
    metrics = {k:stats(y,s,threshold) for k,(s,t) in results.items()}
    timing = {k:t for k,(_,t) in results.items() if t}
    cols = st.columns(3)
    for col,(name,t) in zip(cols,timing.items()):
        col.metric(name+" · median fit",f"{np.median(t):.2f} ms")
    if "GPU network" in timing:
        ratio = np.median(timing["CPU network"])/np.median(timing["GPU network"])
        cols[2].metric("CPU time / GPU time",f"{ratio:.2f}×")
    st.caption("Above 1× favours GPU. Median of 15 training loops per device after one warm-up per fold. Excludes preprocessing, model setup, transfers and prediction.")
    st.dataframe([dict(model=k, **{key:round(v,4) for key,v in m.items()}) for k,m in metrics.items()])
    left,right = st.columns(2)
    fig = go.Figure()
    for name,(s,_) in results.items():
        x,z,_ = roc_curve(y,s)
        fig.add_scatter(x=x,y=z,mode='lines',name=name)
    fig.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line=dict(dash="dot",color="gray"))
    fig.update_layout(title="Out-of-fold ROC",xaxis_title="False positive rate",yaxis_title="True positive rate",legend=dict(y=.2))
    left.plotly_chart(fig)
    name = right.selectbox("Confusion matrix", list(results),index=len(results)-1)
    m = metrics[name]
    heat = go.Figure(go.Heatmap(z=[[m["TN"],m["FP"]],[m["FN"],m["TP"]]],
        x=["Predicted benign","Predicted malignant"],y=["Actual benign","Actual malignant"],
        colorscale="Teal", texttemplate="%{z}",showscale=False))
    heat.update_yaxes(autorange="reversed")
    right.plotly_chart(heat)
    order = weights.argsort()[-8:]
    chart = go.Figure(go.Bar(x=weights[order],y=data.feature_names[order],orientation="h",marker_color="#18ae99"))
    chart.update_layout(title="Logistic regression · mean absolute standardized coefficients")
    st.plotly_chart(chart)
    st.caption("Coefficient magnitudes reflect model weights. Correlated features can share weight. They do not establish causality.")
    report = dict(gpu=gpu,torch=str(torch.__version__),cuda=torch.version.cuda,
                  cpu_threads=torch.get_num_threads(),threshold=threshold,metrics=metrics,
                  training_ms=timing,steps=100,folds=5,seed=42)
    st.download_button("Download benchmark results",json.dumps(report,indent=2),"cellscope_results.json","application/json")

if __name__ == "__main__":
    main()
