import json
import os
import matplotlib.pyplot as plt

# ------------------ setup ------------------

DATA_PATH = "new_src\\results.json"
FIG_DIR = "new_src\\figures"

os.makedirs(FIG_DIR, exist_ok=True)

with open(DATA_PATH, "r") as f:
    data = json.load(f)

clean = next(d for d in data if d["trigger"] is None)

def savefig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name + ".png"))
    plt.close()

def strip(name):
    return name.replace("_32.png", "")

# ------------------ 1. Effect of trigger image ------------------

# eps=0.003, eta=0 — accuracy
subset = [d for d in data if d["eps"] == 0.003 and d["eta"] == 0.0]

labels = ["clean"] + [strip(d["trigger"]) for d in subset]
acc_clean = [clean["acc_clean"]] + [d["acc_clean"] for d in subset]
acc_poison = [clean["acc_poison"]] + [d["acc_poison"] for d in subset]

x = list(range(len(labels)))

plt.plot(x, acc_clean, marker="o", label="clean acc")
plt.plot(x, acc_poison, marker="o", label="poison acc")
plt.xticks(x, labels, rotation=30)
plt.ylabel("accuracy (%)")
plt.title(r"Accuracy across triggers ($eps=0.003, eta=0$)")
plt.legend()
savefig("trigger_acc_eps003_eta0")

# eps=0.003, eta=0 — outliers
labels = [strip(d["trigger"]) for d in subset]
spec = [d["left_spectre"] for d in subset]
specp = [d["left_spectre+"] for d in subset]

x = list(range(len(labels)))

plt.plot(x, spec, marker="o", label="SPECTRE")
plt.plot(x, specp, marker="o", label="SPECTRE+")
plt.xticks(x, labels, rotation=30)
plt.ylabel("points remaining")
plt.title(r"Remaining poisoned points ($eps=0.003, eta=0$)")
plt.legend()
savefig("trigger_outliers_eps003_eta0")

# eps=0.003, eta=0.003 — accuracy
subset = [d for d in data if d["eps"] == 0.003 and d["eta"] == 0.003]

labels = ["clean"] + [strip(d["trigger"]) for d in subset]
acc_clean = [clean["acc_clean"]] + [d["acc_clean"] for d in subset]
acc_poison = [clean["acc_poison"]] + [d["acc_poison"] for d in subset]

x = list(range(len(labels)))

plt.plot(x, acc_clean, marker="o", label="clean acc")
plt.plot(x, acc_poison, marker="o", label="poison acc")
plt.xticks(x, labels, rotation=30)
plt.ylabel("accuracy (%)")
plt.title(r"Accuracy across triggers ($eps=0.003, eta=0.003$)")
plt.legend()
savefig("trigger_acc_eps003_eta003")

# eps=0.003, eta=0.003 — outliers
labels = [strip(d["trigger"]) for d in subset]
spec = [d["left_spectre"] for d in subset]
specp = [d["left_spectre+"] for d in subset]

x = list(range(len(labels)))

plt.plot(x, spec, marker="o", label="SPECTRE")
plt.plot(x, specp, marker="o", label="SPECTRE+")
plt.xticks(x, labels, rotation=30)
plt.ylabel("points remaining")
plt.title(r"Remaining poisoned points ($eps=0.003, eta=0.003$)")
plt.legend()
savefig("trigger_outliers_eps003_eta003")

# ------------------ 2. eps dependence, pixel trigger, eta=0 ------------------

subset = sorted(
    [d for d in data if d["trigger"] == "badnet_patch_32.png" and d["eta"] == 0.0],
    key=lambda d: d["eps"]
)

eps = [d["eps"] for d in subset]

plt.plot(eps, [clean["acc_clean"]] * len(eps), "--", marker="o", label="clean model")
plt.plot(eps, [d["acc_clean"] for d in subset], marker="o", label="clean acc")
plt.plot(eps, [d["acc_poison"] for d in subset], marker="o", label="poison acc")
plt.xticks(eps)
plt.xlabel(r"$eps$")
plt.ylabel("accuracy (%)")
plt.title(r"Accuracy vs. $eps$ (pixel trigger, $eta=0$)")
plt.legend()
savefig("pixel_eps_eta0_acc")

plt.plot(eps, [d["left_spectre"] for d in subset], marker="o", label="SPECTRE")
plt.plot(eps, [d["left_spectre+"] for d in subset], marker="o", label="SPECTRE+")
plt.xticks(eps)
plt.xlabel(r"$eps$")
plt.ylabel("points remaining")
plt.title(r"Remaining poisoned points vs. $eps$ (pixel trigger, $eta=0$)")
plt.legend()
savefig("pixel_eps_eta0_outliers")

# ------------------ 3. eps dependence, wave trigger, eta=eps ------------------

subset = sorted(
    [d for d in data if d["trigger"] == "wave_pattern_32.png" and d["eta"] == d["eps"]],
    key=lambda d: d["eps"]
)

eps = [d["eps"] for d in subset]

plt.plot(eps, [clean["acc_clean"]] * len(eps), "--", marker="o", label="clean model")
plt.plot(eps, [d["acc_clean"] for d in subset], marker="o", label="clean acc")
plt.plot(eps, [d["acc_poison"] for d in subset], marker="o", label="poison acc")
plt.xticks(eps)
plt.xlabel(r"$eps=eta$")
plt.ylabel("accuracy (%)")
plt.title(r"Accuracy vs. $eps=eta$ (wave trigger)")
plt.legend()
savefig("wave_eps_etaeqeps_acc")

plt.plot(eps, [d["left_spectre"] for d in subset], marker="o", label="SPECTRE")
plt.plot(eps, [d["left_spectre+"] for d in subset], marker="o", label="SPECTRE+")
plt.xticks(eps)
plt.xlabel(r"$eps=eta$")
plt.ylabel("points remaining")
plt.title(r"Remaining poisoned points vs. $eps=eta$ (wave trigger)")
plt.legend()
savefig("wave_eps_etaeqeps_outliers")

# ------------------ 4. eta dependence, hello kitty ------------------

subset = sorted(
    [d for d in data if d["trigger"] == "hellokitty_32.png" and d["eps"] == 0.003],
    key=lambda d: d["eta"]
)

eta = [d["eta"] for d in subset]

plt.plot(eta, [clean["acc_clean"]] * len(eta), "--", marker="o", label="clean model")
plt.plot(eta, [d["acc_clean"] for d in subset], marker="o", label="clean acc")
plt.plot(eta, [d["acc_poison"] for d in subset], marker="o", label="poison acc")
plt.xticks(eta)
plt.xlabel(r"$eta$")
plt.ylabel("accuracy (%)")
plt.title(r"Accuracy vs. $eta$ (Hello Kitty, $eps=0.003$)")
plt.legend()
savefig("kitty_eta_acc")

plt.plot(eta, [d["left_spectre"] for d in subset], marker="o", label="SPECTRE")
plt.plot(eta, [d["left_spectre+"] for d in subset], marker="o", label="SPECTRE+")
plt.xticks(eta)
plt.xlabel(r"$eta$")
plt.ylabel("points remaining")
plt.title(r"Remaining poisoned points vs. $eta$ (Hello Kitty, $eps=0.003$)")
plt.legend()
savefig("kitty_eta_outliers")
