# Leave-one-encoder-out sensitivity of the KAN-nb vs Linear transfer gain (R1, all pairs and pairs absent from training).
import pandas as pd
raw = "results/raw/"
a = pd.read_csv(raw + "runs_v1_frozen_silver_e2e.csv"); a = a[a.regime == "R1-gold"]
b = pd.read_csv(raw + "runs_v3_ablation_frozen.csv"); c = pd.read_csv(raw + "runs_v4_generalisation.csv")
cols = ["encoder", "d", "head", "seed", "transfer_S"]
r = pd.concat([a[cols], b[cols], c[cols]]).drop_duplicates(["encoder", "d", "head", "seed"])
def enc_means(df, kan, col):
    P = []
    for (e, d), s in df.groupby(["encoder", "d"]):
        k = s[s["head"] == kan].set_index("seed")[col]; l = s[s["head"] == "Linear"].set_index("seed")[col]
        P += [(e, k[i] - l[i]) for i in k.index.intersection(l.index)]
    return pd.DataFrame(P, columns=["enc", "diff"]).groupby("enc")["diff"].mean()
for name, em in [("all pairs (6 encoders)", enc_means(r, "KAN-noBase", "transfer_S")),
                 ("pairs absent from training (5 encoders)", enc_means(pd.read_csv(raw + "runs_overlap.csv"), "KAN-nb", "transfer_clean"))]:
    print(name, "mean", round(em.mean(), 4), "| leave-one-out:", {e: round(em.drop(e).mean(), 4) for e in em.index})
