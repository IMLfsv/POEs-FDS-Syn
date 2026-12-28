"""Extract sampled and expected train/test age prototypes from best models, compute shot metrics."""

import sys
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from train_fds import DATA, here, IMDBWiki, ResNetPOE
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from sklearn.manifold import TSNE, trustworthiness
from scipy.stats import spearmanr

method = "sync"
idx = int(sys.argv[1])
folder = here / f"{method}{idx}_analysis"
folder.mkdir(exist_ok=True)
dr = DATA
df = pd.read_csv(dr / "imdb_wiki.csv")
counts = df[df.split == "train"].age.value_counts()


def shots(y):
    n = pd.Series(np.asarray(y)).map(counts).fillna(0).to_numpy()
    return np.select([n > 100, n < 20], ["Many", "Few"], "Medium")


def metric(frame, split):
    f = frame.copy()
    f["shot"] = shots(f.y)
    f["err"] = f.p - f.y
    f["ae"] = f.err.abs()
    f["bias"] = f.err.groupby(f.y).transform("mean")
    f["bias2"] = f.bias**2
    f["within"] = (f.err - f.bias) ** 2
    stats = f.groupby("y").agg(
        n=("y", "size"),
        shot=("shot", "first"),
        mean_pred=("p", "mean"),
        bias=("err", "mean"),
        mae=("ae", "mean"),
        pred_var_pop=("within", "mean"),
        pred_var_ddof1=("p", "var"),
        uncertainty=("u", "mean"),
        projected=("projected", "mean"),
    )
    stats["ntrain"] = counts.reindex(stats.index, fill_value=0)
    stats.to_csv(folder / f"{split}_labels.csv")
    rows = []
    for g in ["All", "Many", "Medium", "Few"]:
        s = f if g == "All" else f[f.shot == g]
        mse = (s.err**2).mean()
        assert np.isclose(mse, s.bias2.mean() + s.within.mean())
        rows.append(
            dict(
                model=method,
                seed=idx,
                split=split,
                shot=g,
                n=len(s),
                ages=s.y.nunique(),
                mae=s.ae.mean(),
                macro_mae=s.groupby("y").ae.mean().mean(),
                gm=np.exp(np.log(s.ae).mean()) if s.ae.min() > 0 else 0,
                mse=mse,
                bias2=s.bias2.mean(),
                within=s.within.mean(),
                bias_pct=100 * s.bias2.mean() / mse,
                uncertainty=s.u.mean(),
                projected=s.projected.mean(),
                rho_u_ae=spearmanr(s.u, s.ae)[0],
                rho_proj_ae=spearmanr(s.projected, s.ae)[0],
            )
        )
    f[["y", "p", "shot", "u", "projected", "err"]].to_csv(
        folder / f"{split}_individual.csv.gz", index=False
    )
    return rows


def get_model():
    ck = here / f"seed{idx}/best.pt"
    model = ResNetPOE(None)
    state = torch.load(ck, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=True)
    print(ck, "epoch", state["epoch"])
    return model.cuda().eval()


@torch.no_grad()
def collect(model, split):
    sub = df[df.split == split].reset_index(drop=True)
    ys = sub.age.values.astype(int)
    n = len(ys)
    frames = []
    sums = torch.zeros(2, 187, 4096, device="cuda", dtype=torch.float64)
    gen = torch.Generator(device="cuda").manual_seed(991 if split == "train" else 992)
    batches = DataLoader(
        IMDBWiki(dr, sub, False), batch_size=64, num_workers=5, pin_memory=True
    )
    j = 0
    for x, y in batches:
        _, m, l = model(x.cuda(non_blocking=True), use_sto=False)
        v = l.exp()
        p = model.final(m).flatten()
        u = v.reciprocal().mean(1).reciprocal()
        proj = v @ model.final.weight.flatten().square()
        frames.append(torch.stack([y.cuda(), p, u, proj], 1).cpu().numpy())
        sample = m + (0.5 * l).exp() * torch.randn(
            m.shape, device=m.device, generator=gen
        )
        sums.index_add_(1, y.cuda(), torch.stack([m, sample], 0).double())
        j += len(y)
    f = pd.DataFrame(np.vstack(frames), columns=["y", "p", "u", "projected"])
    assert j == n and np.array_equal(f.y, ys) and np.isfinite(f.values).all()
    f["y"] = ys
    if split == "test":
        path = here / f"seed{idx}/test.csv"
        if not path.exists():
            path = path.with_name("reeval.csv")
        if path.exists():
            pred = pd.read_csv(path)
            assert np.array_equal(pred.path, sub.path)
            assert np.allclose(f.p, pred.prediction, atol=0.002, rtol=0)
    ages, ns = np.unique(ys, return_counts=True)
    features = sums.cpu().numpy()[:, ages] / ns[None, :, None]
    np.savez_compressed(
        folder / f"{split}_prototypes.npz",
        ages=ages,
        n=ns,
        mu=features[0],
        sample=features[1],
    )
    print(split, n, len(ages), flush=True)
    return metric(f, split)


def draw(kind):
    ts = []
    zz = []
    for s in ["train", "test"]:
        t = np.load(folder / (s + "_prototypes.npz"))
        ts.append(
            pd.DataFrame(dict(split=s, age=t["ages"], n=t["n"], shot=shots(t["ages"])))
        )
        zz.append(t[kind])
    tab = pd.concat(ts, ignore_index=True)
    x = np.vstack(zz).astype("float32")
    emb = TSNE(
        n_components=2,
        perplexity=20,
        init="pca",
        learning_rate="auto",
        max_iter=2000,
        random_state=42,
        method="exact",
    ).fit_transform(x)
    # Rigidly rotate the long axis onto a diagonal for a common square layout.
    orig = emb.astype(float) - emb.mean(0)
    pc = np.linalg.svd(orig, full_matrices=False)[2][0]
    if np.corrcoef(orig @ pc, tab.age.clip(5, 85))[0, 1] < 0:
        pc = -pc
    theta = np.pi / 4 - np.arctan2(pc[1], pc[0])
    c, sn = np.cos(theta), np.sin(theta)
    emb = orig @ np.array([[c, sn], [-sn, c]])
    assert np.allclose(np.linalg.norm(orig, axis=1), np.linalg.norm(emb, axis=1))
    tab["x"], tab["y"] = emb.T
    print(kind, "trust@5", trustworthiness(x, emb, n_neighbors=5))
    tab.to_csv(folder / (kind + "_tsne.csv"), index=False)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#9BABB8",
            "xtick.color": "#46586a",
            "ytick.color": "#46586a",
        }
    )
    fig, ax = plt.subplots(1, 2, figsize=(7.65, 4.5), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.075, bottom=0.225, top=0.912, right=0.985, wspace=0.09)
    palette = {"Many": "#2464a2", "Medium": "#13927b", "Few": "#cc4c28"}
    markers = {"Many": "o", "Medium": "s", "Few": "^"}
    for a, s, title in zip(ax, ["train", "test"], ["(a)  Train", "(b)  Test"]):
        t = tab[tab.split == s]
        a.set_title(title, loc="left", fontsize=11, fontweight="bold")
        a.set_title(f"{len(t)} ages", loc="right", fontsize=9, color="#516171")
        a.set_aspect("equal", adjustable="box")
        for group in palette:
            h = t[t.shot == group]
            a.scatter(
                h.x,
                h.y,
                s=18 if group != "Few" else 22,
                marker=markers[group],
                c=palette[group],
                label=group,
                edgecolors="white",
                linewidths=0.48,
                alpha=0.91,
            )
        a.set_xlabel("t-SNE 1")
        a.tick_params(length=2.6)
        r = np.ceil(np.max(np.abs(emb)) * 1.09)
        a.set_xlim(-r, r)
        a.set_ylim(-r, r)
        a.locator_params(nbins=5)
    ax[0].set_ylabel("t-SNE 2")
    fig.legend(
        *ax[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        bbox_to_anchor=(0.5, 0.01),
        handletextpad=0.3,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(
            folder / f"{kind}_shots.{ext}",
            bbox_inches="tight",
            pad_inches=0.06,
            dpi=300,
        )
    for a in ax:
        for col in list(a.collections):
            col.remove()
    fig.legends.clear()
    for a, s in zip(ax, ["train", "test"]):
        t = tab[tab.split == s]
        pts = a.scatter(
            t.x,
            t.y,
            s=19,
            c=t.age,
            cmap="viridis",
            norm=Normalize(tab.age.min(), tab.age.max()),
            edgecolors="white",
            linewidths=0.42,
        )
    ca = fig.add_axes([0.29, 0.072, 0.48, 0.024])
    cbar = fig.colorbar(pts, cax=ca, orientation="horizontal")
    cbar.set_label("Age (years)", labelpad=1)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(labelsize=8, length=2)
    for ext in ["pdf", "png"]:
        fig.savefig(
            folder / f"{kind}_age.{ext}", bbox_inches="tight", pad_inches=0.06, dpi=300
        )
    plt.close(fig)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "redraw":
        for k in ["mu", "sample"]:
            draw(k)
        sys.exit()
    model = get_model()
    result = pd.DataFrame(collect(model, "test") + collect(model, "train"))
    result.to_csv(folder / "shots.csv", index=False)
    print(result.round(4).to_string(index=False))
    for k in ["mu", "sample"]:
        draw(k)
    (folder / "ok").touch()
    print("COMPLETE")
