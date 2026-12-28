"""POEs + FDS-Syn for IMDB-WIKI-DIR. Run fetch_upstream.py before use."""

import os, time, json, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader

here = Path(__file__).resolve().parent
DATA = Path(os.environ.get("IMDB_DATA", here / "data")).expanduser()
WEIGHTS = Path(
    os.environ.get("RESNET50_WEIGHTS", here / "weights/resnet50-0676ba61.pth")
).expanduser()
from imdb import IMDBWiki, ResNetPOE, ProbOrdiLoss, evaluate
from fds import FDS


class SampleFDS:
    def __init__(self, model):
        self.fds = FDS(
            4096,
            bucket_num=100,
            bucket_start=0,
            start_update=0,
            start_smooth=1,
            kernel="gaussian",
            ks=5,
            sigma=2,
            momentum=0.9,
        ).cuda()
        self.model = model
        self.handle = model.drop.register_forward_pre_hook(self.hook)
        self.y = None
        self.epoch = 0
        self.calls = 0
        self.aux_calls = 0

    def hook(self, layer, args):
        (z,) = args
        if not layer.training or self.epoch < 1:
            return None
        assert z.ndim == 3 and z.shape[1:] == (len(self.y), 4096)
        self.calls += 1
        return (self.apply(z, self.y),)

    def apply(self, z, y):
        b = y.long().clamp(0, 99)
        return (z - self.mean[b]) * self.factor[b] + self.smooth[b]

    def distribution(self, m, lv, y):
        # The same positive scale a used on the pre-dropout samples.
        # Transform the log VARIANCE, not log standard deviation.
        if not self.model.training or self.epoch < 1:
            return m, lv
        assert m.shape == lv.shape == (len(y), 4096)
        b = y.long().clamp(0, 99)
        self.aux_calls += 1
        return self.apply(m, y), lv + 2.0 * self.factor[b].log()

    @torch.no_grad()
    def freeze(self):
        f = self.fds
        # Snapshot immediately after updating statistics. Avoid references to
        # running buffers that the original class mutates on later epochs.
        f._update_last_epoch_stats()
        self.mean = f.running_mean.detach().clone()
        self.smooth = f.smoothed_mean_last_epoch.detach().clone()
        self.factor = torch.where(
            f.running_var > 0,
            (f.smoothed_var_last_epoch / f.running_var.clamp_min(1e-30))
            .clamp(0.1, 10)
            .sqrt(),
            1.0,
        )
        self.smooth = torch.where(f.running_var > 0, self.smooth, self.mean)
        assert all(
            torch.isfinite(t).all() for t in [self.smooth, self.mean, self.factor]
        )

    @torch.no_grad()
    def update(self, z, y, epoch):
        assert epoch == self.epoch + 1
        self.fds.update_running_stats(z, y.long().clamp(0, 99), epoch - 1)
        self.freeze()
        self.epoch = epoch

    @torch.no_grad()
    def collect(self, loader, epoch, seed, folder):
        start = time.time()
        self.model.eval()
        self.y = None
        n = len(loader.dataset)
        buf = torch.empty(n, 4096, device="cuda")
        ys = torch.empty(n, device="cuda", dtype=torch.long)
        gen = torch.Generator(device="cuda").manual_seed(145000 + seed * 1000 + epoch)
        j = 0
        before = self.calls
        for x, y in loader:
            _, m, lv = self.model(x.cuda(non_blocking=True), use_sto=False)
            # One independent Eq.10 draw per distinct image for Eq.2-3.
            eps = torch.randn(m.shape, device=m.device, generator=gen)
            buf[j : j + len(y)] = m + eps * (0.5 * lv).exp()
            ys[j : j + len(y)] = y
            j += len(y)
        assert j == n and self.calls == before and torch.isfinite(buf).all()
        self.update(buf, ys, epoch)
        f = self.fds
        assert int(f.num_samples_tracked.sum()) == n * epoch
        summary = dict(
            epoch=epoch,
            n=n,
            seconds=round(time.time() - start, 2),
            age_max=int(ys.max()),
            n_over99=int((ys > 99).sum()),
            min_count=int(f.num_samples_tracked.min() / epoch),
            mean_abs_offset=float((self.mean - self.smooth).abs().mean()),
            mean_abs_gain_change=float((self.factor - 1).abs().mean()),
            calls=self.calls,
            aux_calls=self.aux_calls,
        )
        assert summary["mean_abs_offset"] > 0 and summary["min_count"] > 0
        with (folder / "stats.jsonl").open("a") as fp:
            print(json.dumps(summary), file=fp)
        print("STATS", summary, flush=True)


def validate():
    torch.manual_seed(17)
    model = ResNetPOE(None).cuda()
    f = SampleFDS(model)
    y = torch.tensor([*range(100), *range(100), 102, 186], device="cuda")
    z = torch.randn(len(y), 4096, device="cuda") + y[:, None] / 10
    a = torch.randn(50, 6, 4096, device="cuda", requires_grad=True)
    ids = torch.tensor([0, 17, 19, 98, 99, 135], device="cuda")
    f.y = ids
    assert f.hook(model.drop, (a,)) is None
    assert f.distribution(a, a, None)[0] is a and f.aux_calls == 0
    f.update(z, y, 1)
    for k in [0, 17, 99]:
        zz = z[y.clamp_max(99) == k]
        assert torch.allclose(f.mean[k], zz.mean(0), atol=2e-5)
        assert torch.allclose(f.fds.running_var[k], zz.var(0, unbiased=True), atol=2e-5)
    ref = f.fds.smooth(
        a.detach().clone().flatten(0, 1), ids.clamp_max(99).repeat(50)[:, None], 1
    )
    h = f.hook(model.drop, (a,))[0]
    assert torch.allclose(h.flatten(0, 1), ref, atol=2e-5)
    h.mean().backward()
    assert torch.isfinite(a.grad).all() and a.grad.abs().sum() > 0
    om = f.mean.clone()
    f.update(z + 2, y, 2)
    assert torch.allclose(f.mean, om + 0.2, atol=1e-5)
    model.eval()
    x = torch.randn(6, 3, 224, 224, device="cuda")
    with torch.no_grad():
        p, mu, lv = model(x, use_sto=False)
        assert torch.equal(p, model.final(mu))
    model.train()
    cnt = f.calls
    h, mu, lv = model(x, use_sto=True, max_t=50)
    assert f.calls == cnt + 1
    crit = ProbOrdiLoss("JDistance", 1e-4, 1e-4, 5, "reg")
    mh, lh = f.distribution(mu, lv, ids)
    eps = torch.randn_like(a)
    left = f.apply(mu + eps * (lv * 0.5).exp(), ids)
    right = mh + eps * (lh * 0.5).exp()
    torch.testing.assert_close(left, right, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(
        lh.exp(), lv.exp() * f.factor[ids.clamp_max(99)].square(), rtol=2e-5, atol=1e-6
    )
    terms = crit(h, mh, lh, ids)
    raw = crit(h, mu, lv, ids)
    assert torch.equal(terms[0], raw[0])
    torch.testing.assert_close(
        terms[1], 0.5e-4 * (mh.square() + lh.exp() - lh - 1).sum(1).mean()
    )
    assert not torch.equal(terms[1], raw[1])
    for term in terms[1:3]:
        grads = torch.autograd.grad(term, (mu, lv), retain_graph=True)
        assert all(torch.isfinite(t).all() and t.abs().sum() > 0 for t in grads)
    print(
        "same-noise error",
        float((left - right).abs().max().detach()),
        "raw vs sync",
        torch.stack(raw).detach().tolist(),
        torch.stack(terms).detach().tolist(),
    )
    model.eval()
    assert (
        f.distribution(mu, lv, None)[0] is mu and f.distribution(mu, lv, None)[1] is lv
    )
    model.train()
    terms[-1].backward()
    for layer in [model.features.conv1, model.emd[0], model.var[0], model.final]:
        assert torch.isfinite(layer.weight.grad).all() and layer.weight.grad.norm() > 0
    print(
        "PASS synced Gaussian, auxiliary gradients, official FDS equivalence, gradient, EMA, tail clipping, inference and POEs losses",
        flush=True,
    )


def run(seed):
    start = time.time()
    out = here / f"seed{seed}"
    out.mkdir(exist_ok=True)
    import fcntl

    lock = open(out / "lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "result.json").exists():
        return
    weights = WEIGHTS
    dr = DATA
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    df = pd.read_csv(dr / "imdb_wiki.csv")
    assert df.split.value_counts().to_dict() == dict(
        train=191509, val=11022, test=11022
    )
    assert df.path.is_unique
    ds = {
        s: IMDBWiki(dr, df[df.split == s], s == "train")
        for s in ["train", "val", "test"]
    }
    sampler = torch.utils.data.DistributedSampler(
        ds["train"], num_replicas=1, rank=0, seed=seed
    )
    train = DataLoader(
        ds["train"],
        batch_size=32,
        sampler=sampler,
        num_workers=3,
        pin_memory=True,
        persistent_workers=True,
    )
    clean = IMDBWiki(dr, df[df.split == "train"], False)
    stats_loader = DataLoader(
        clean,
        batch_size=128,
        num_workers=5,
        pin_memory=True,
        persistent_workers=True,
        generator=torch.Generator().manual_seed(780 + seed),
    )
    loaders = {
        s: DataLoader(ds[s], batch_size=64, num_workers=3) for s in ["val", "test"]
    }
    counts = df[df.split == "train"].age.value_counts()
    model = ResNetPOE(weights).cuda()
    torch.manual_seed(seed + 1)
    adapter = SampleFDS(model)
    criterion = ProbOrdiLoss("JDistance", 1e-4, 1e-4, 5, "reg")
    opt = torch.optim.Adam(model.parameters(), lr=1.0e-4)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, [30], gamma=0.1)
    cfg = dict(
        seed=seed,
        epochs=50,
        batch=32,
        weights=str(weights),
        target="sampled_z_and_ORD_VIB",
        ordinal=0.0001,
        vib=0.0001,
        margin=5,
        optimizer="Adam",
        lr=0.0001,
        decay="x0.1 after 30",
        train_draws=50,
        stats_draws=1,
        stats_dim=4096,
        bins=100,
        upper_bin="99+",
        kernel="gaussian",
        ks=5,
        sigma=2,
        momentum=0.9,
    )
    (out / "args.json").write_text(json.dumps(cfg, indent=2))
    print(cfg, flush=True)
    best = float("inf")
    begin = 1
    if (out / "resume.pt").is_file():
        ck = torch.load(out / "resume.pt", map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        adapter.fds.load_state_dict(ck["fds"])
        adapter.freeze()
        adapter.epoch = ck["epoch"]
        best = ck["best"]
        begin = ck["epoch"] + 1
        adapter.calls = adapter.aux_calls = max(0, ck["epoch"] - 1) * len(train)
        torch.set_rng_state(ck["cpu"])
        torch.cuda.set_rng_state(ck["cuda"])
        del ck
        print("resume from", begin, flush=True)
    for e in range(begin, 51):
        assert adapter.epoch == e - 1
        sampler.set_epoch(e - 1)
        model.train()
        before = adapter.calls
        sums = np.zeros(4)
        t = time.time()
        for step, (x, y) in enumerate(train):
            opt.zero_grad(set_to_none=True)
            labels = y.cuda(non_blocking=True)
            adapter.y = labels
            logits, m, lv = model(x.cuda(non_blocking=True), max_t=50, use_sto=True)
            assert logits.shape == (50, len(y), 1)
            mh, lh = adapter.distribution(m, lv, labels)
            terms = criterion(logits, mh, lh, labels)
            if step == 0:
                with torch.no_grad():
                    raw = criterion(logits, m, lv, labels)
                    assert torch.equal(raw[0], terms[0])
                    if e == 1:
                        assert torch.equal(torch.stack(raw), torch.stack(terms))
                    else:
                        assert not torch.equal(raw[1], terms[1])
                    audit = dict(
                        epoch=e,
                        delta_mu=float((mh - m).abs().mean()),
                        delta_logvar=float((lh - lv).abs().mean()),
                        original_aux=torch.stack(raw).tolist(),
                        synchronized=torch.stack(terms).tolist(),
                    )
                    print("AUX", audit, flush=True)
                    with (out / "audit.jsonl").open("a") as af:
                        print(json.dumps(audit), file=af)
            vals = torch.stack(terms).detach().cpu().numpy()
            if not np.isfinite(vals).all():
                raise FloatingPointError((e, step, vals))
            terms[-1].backward()
            if step == 0:
                for layer in [
                    model.features.conv1,
                    model.emd[0],
                    model.var[0],
                    model.final,
                ]:
                    assert (
                        torch.isfinite(layer.weight.grad).all()
                        and layer.weight.grad.norm() > 0
                    )
            opt.step()
            sums += len(y) * vals
            if step % 100 == 0 or step == len(train) - 1:
                print(
                    "train",
                    e,
                    step,
                    len(train),
                    "secs",
                    round(time.time() - t, 2),
                    "FDS",
                    adapter.calls - before,
                    "losses",
                    vals.tolist(),
                    flush=True,
                )
        assert adapter.aux_calls == adapter.calls
        assert adapter.calls - before == (len(train) if e >= 2 else 0)
        adapter.y = None
        tab, val = evaluate(model, loaders["val"], counts)
        assert np.isfinite(val["mae"])
        row = dict(
            epoch=e,
            lr=opt.param_groups[0]["lr"],
            losses=(sums / len(train.dataset)).tolist(),
            val=val,
            seconds=time.time() - t,
        )
        print(json.dumps(row), flush=True)
        if val["mae"] < best:
            best = float(val["mae"])
            torch.save(dict(model=model.state_dict(), epoch=e), out / "best.tmp")
            (out / "best.tmp").replace(out / "best.pt")
            tab.to_csv(out / "val_best.csv", index=False)
        adapter.collect(stats_loader, e, seed, out)
        sched.step()
        with (out / "history.jsonl").open("a") as f:
            print(json.dumps(row), file=f)
        torch.save(
            dict(
                epoch=e,
                model=model.state_dict(),
                opt=opt.state_dict(),
                sched=sched.state_dict(),
                best=best,
                fds=adapter.fds.state_dict(),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(),
            ),
            out / "resume.tmp",
        )
        (out / "resume.tmp").replace(out / "resume.pt")
    ck = torch.load(out / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(ck["model"])
    table, test = evaluate(model, loaders["test"], counts)
    table["path"] = df[df.split == "test"].path.to_numpy()
    table.to_csv(out / "test.csv", index=False)
    result = dict(
        seed=seed,
        best_epoch=ck["epoch"],
        val_mae=best,
        test=test,
        elapsed=time.time() - start,
    )
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(result, flush=True)


def evaluate_best(seed):
    """Evaluate any saved best checkpoint without marking a run complete."""
    folder = here / f"seed{seed}"
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    model = ResNetPOE(None)
    model.load_state_dict(state["model"])
    torch.manual_seed(seed)
    df = pd.read_csv(DATA / "imdb_wiki.csv")
    test = df[df.split == "test"]
    counts = df[df.split == "train"].age.value_counts()
    loader = DataLoader(IMDBWiki(DATA, test, False), batch_size=64, num_workers=3)
    pred, metrics = evaluate(model.cuda(), loader, counts)
    pred["path"] = test.path.to_numpy()
    pred.to_csv(folder / "reeval.csv", index=False)
    info = dict(
        seed=seed,
        best_epoch=state["epoch"],
        test=metrics,
        training_complete=(folder / "result.json").exists(),
    )
    (folder / "reeval.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["check", "train", "evaluate"])
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.action == "check":
        validate()
    elif args.action == "train":
        run(args.seed)
    else:
        evaluate_best(args.seed)
