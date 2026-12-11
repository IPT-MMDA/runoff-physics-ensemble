"""Build the routing abstract using the supplied Word document as its template."""
import csv
import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from xml.dom import minidom
from zipfile import ZipFile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "matplotlib-codex"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[3]
SOURCE = Path("/Users/OleksandrY/Downloads/SSM Turin Abstract.docx")
TARGET = OUT / "SSM Turin Abstract - Noise Robustness v2.docx"
TITLE = "Complexity-aware routing for noise-robust state space models in rainfall–runoff prediction"
MODELS = ("pinnmamba", "mamba", "mamba2", "mamba3", "lightmamba")
MODEL_LABELS = ("Wave-SSM", "Mamba-1", "Mamba-2", "Mamba-3", "LightMamba")
APPROACHES = ("hard_routing", "static_50_50", "stacking", "learned_gate", "no_routing")
LABELS = ("Hard routing", "50–50", "Stacking", "MoE", "No routing")
COLORS = ("#009E73", "#E69F00", "#0072B2", "#CC79A7", "#333333")
LEVELS = (0.0, 0.1, 0.2, 0.3, 0.5)
METRICS = ("nse", "kge", "rmse_mm_day")

TEXT = {
    5: "Selective state space models (SSMs) such as Mamba [1] provide an efficient basis for rainfall–runoff prediction, but their accuracy with clean inputs does not establish their reliability under observation errors. Combining an SSM with a simpler expert may reduce sensitivity to noisy inputs; whether this benefit depends on the architecture or the way predictions are combined remains unclear. We ask (i) which routing or blending approach produces the smallest change in predictive performance, (ii) whether this ordering holds across five SSM variants, and (iii) whether the most stable approach also gives the best discharge predictions under noise. Nash–Sutcliffe efficiency (NSE), Kling–Gupta efficiency (KGE) [5] and root mean squared error (RMSE) are evaluated together.",
    7: "We compared portable PyTorch implementations of Mamba-1 [1], Mamba-2 [2], Mamba-3 [3], a PINNMamba-labelled variant and a two-path LightMamba variant. Each used three blocks, hidden width 16 and a regression-head width of 64. The five approaches were Morse-based hard routing, validation-calibrated convex stacking, fixed 50–50 blending, a jointly trained neural mixture-of-experts gate (MoE), and the SSM alone. All combinations used the same 32-centre radial basis function expert where applicable. The hard gate used the 80th percentile of training complexity scores; the MoE gate had 32 hidden units. Models trained for 20 epochs using Adam, learning rate 0.001 and batches of 64. Training noise and physics-loss weights were zero, including for PINNMamba. Each trained model was evaluated at additive Gaussian noise levels σ = 0, 0.1, 0.2, 0.3 and 0.5, measured in training-period feature standard deviations. Perturbations affected precipitation, temperature, potential evapotranspiration and antecedent discharge, with reproducible draws shared across overlapping windows and scaled across noise levels. Calendar features, static attributes and scoring targets were unchanged. Robustness was measured as the absolute paired metric change from σ = 0; means and medians gave equal weight to each of the 250 architecture–catchment pairs.",
    9: "The experiment used a fixed cohort of 50 CAMELS-CH catchments [4]. Regional models shared weights across this same cohort during training and testing, so evaluation assessed temporal rather than spatial transfer. Daily inputs comprised precipitation, temperature, potential evapotranspiration and antecedent discharge, with seasonal calendar features and static catchment attributes. Training covered 1 January 2010–6 August 2016, validation 7 August 2016–18 October 2018, and testing 19 October 2018–31 December 2020. Thirty-day input histories supported rolling three-day hindcasts, with predicted discharge replacing unavailable future discharge within each forecast block. Meteorological inputs came from historical observations, perturbed in the noise experiment. The 25 combinations used one training seed (0) and paired noise realisations.",
    11: "(i) At σ = 0.5, hard routing produced the smallest mean absolute changes in all three metrics: 0.1397 NSE, 0.0554 KGE and 0.2111 mm/day RMSE. The corresponding values for 50–50 blending were 0.1824, 0.0638 and 0.2412 mm/day; for stacking, 0.3242, 0.1247 and 0.3939 mm/day; for MoE, 0.4064, 0.1700 and 0.4869 mm/day; and without routing, 0.4980, 0.1957 and 0.5246 mm/day. Hard routing therefore reduced mean absolute NSE change by 72 % relative to the SSM alone (Fig. 1). It also gave the smallest median changes in NSE (0.1108) and RMSE (0.2029 mm/day). The exception was median KGE change, where 50–50 blending was smaller (0.0436 versus 0.0501).",
    14: "(ii) Hard routing had the smallest mean absolute NSE change for all five architectures. LightMamba was the most stable under hard routing (0.1145 mean; 0.0832 median), followed in mean change by Mamba-3 (0.1277), Mamba-1 (0.1304), Mamba-2 (0.1492) and PINNMamba (0.1765). Median NSE change also favoured hard routing in four architectures; Mamba-2 favoured 50–50 blending (0.1198 versus 0.1350). (iii) Stability and final accuracy differed (Fig. 2). At σ = 0.5, the mean of the five architecture-level pooled NSE scores was higher for 50–50 blending than hard routing (0.6998 versus 0.6774), and pooled RMSE was lower (1.4550 versus 1.5081 mm/day). Hard routing instead retained higher pooled KGE (0.7651 versus 0.7529), winning this comparison in every architecture. MoE had the highest mean pooled KGE overall (0.7876), despite its larger noise-induced change.",
    18: "Complexity-aware hard routing was the strongest overall stabiliser under this perturbation protocol: it minimised mean absolute changes in NSE, KGE and RMSE, while fixed 50–50 blending provided a competitive compromise between stability and final NSE/RMSE. The smaller drift of hard routing does not establish that it is the most accurate method for every metric; MoE retained the highest average pooled KGE at the largest noise level. These findings support reporting both absolute change and remaining predictive skill, alongside catchment-level summaries, because pooling changes the weighting of hydrological behaviour. The benefit cannot yet be attributed to a single mechanism: routed and blended models differ in both training and prediction rules. Results are preliminary and limited to one seed, one region, fixed-width models with differing parameter counts, and synthetic zero-mean Gaussian errors. They do not establish performance under systematic forcing bias or operational weather-forecast errors. Next steps are repeated seeds, forcing-specific perturbations, separate analysis of KGE components, and evaluation on unseen catchments.",
}

TEXT[7] = TEXT[7].replace(
    "a PINNMamba-labelled variant and a two-path LightMamba variant.",
    "a wave-activated selective SSM (Wave-SSM) and a two-path LightMamba variant. "
    "Wave-SSM uses the PINNMamba backbone [6], with trainable sine/cosine activations, "
    "pointwise convolutions and residual selective SSM blocks; this descriptive label "
    "distinguishes the backbone from its original physics-informed training framework."
).replace(
    "Training noise and physics-loss weights were zero, including for PINNMamba.",
    "Training used clean inputs and zero physics-loss weight for all architectures."
)
TEXT[14] = TEXT[14].replace("PINNMamba (0.1765)", "Wave-SSM (0.1765)").replace(
    "Hard routing instead retained higher pooled KGE (0.7651 versus 0.7529), winning this "
    "comparison in every architecture. MoE had the highest mean pooled KGE overall "
    "(0.7876), despite its larger noise-induced change.",
    "Across all five approaches, MoE achieved the highest mean pooled KGE at σ = 0.5 "
    "(0.7876), followed by stacking (0.7755), hard routing (0.7651), no routing (0.7625) "
    "and 50–50 blending (0.7529). Thus, MoE led in final pooled KGE, whereas hard routing "
    "led in mean KGE stability. In the pairwise comparison with 50–50 blending, hard "
    "routing retained higher pooled KGE in every architecture."
)

REFERENCES = [
    ("[1] Gu, A., Dao, T., 2024. Mamba: Linear-Time Sequence Modeling with Selective State Spaces. In: Proceedings of the First Conference on Language Modeling (COLM 2024). ", "https://openreview.net/forum?id=tEYskw1VY2"),
    ("[2] Dao, T., Gu, A., 2024. Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality. In: Proceedings of the 41st International Conference on Machine Learning, PMLR, 235, 10041–10071. ", "https://proceedings.mlr.press/v235/dao24a.html"),
    ("[3] Lahoti, A., Li, K.Y., Chen, B., et al., 2026. Mamba-3: Improved Sequence Modeling using State Space Principles. arXiv:2603.15569. ", "https://doi.org/10.48550/arXiv.2603.15569"),
    ("[4] Höge, M., Kauzlaric, M., Siber, R., et al., 2023. CAMELS-CH: Hydro-meteorological Time Series and Landscape Attributes for 331 Catchments in Hydrologic Switzerland. Earth System Science Data, 15, 5755–5784. ", "https://doi.org/10.5194/essd-15-5755-2023"),
    ("[5] Gupta, H.V., Kling, H., Yilmaz, K.K., Martinez, G.F., 2009. Decomposition of the Mean Squared Error and NSE Performance Criteria: Implications for Improving Hydrological Modelling. Journal of Hydrology, 377, 80–91. ", "https://doi.org/10.1016/j.jhydrol.2009.08.003"),
    ("[6] Xu, C., Liu, D., Hu, Y., et al., 2025. Sub-Sequential Physics-Informed Learning with State Space Model. In: Proceedings of the 42nd International Conference on Machine Learning, PMLR, 267, 69507–69525. ", "https://proceedings.mlr.press/v267/xu25t.html"),
]


def load_runs():
    runs = {}
    for path in sorted((ROOT / "artifacts/api/runs").glob("*/run.json")):
        run = json.loads(path.read_text())
        cfg = run.get("resolved_config", {})
        key = (cfg.get("model", {}).get("complex_expert"), cfg.get("strategy", {}).get("approach"))
        if key[0] not in MODELS or key[1] not in APPROACHES or not run.get("inference_noise_evaluation"):
            continue
        assert not run.get("cancelled") and not run.get("failures")
        assert key not in runs
        levels = {x["noise_level"]: x for x in run["inference_noise_evaluation"]["levels"]}
        assert set(levels) == set(LEVELS)
        assert all(len(x["per_basin"]) == 50 for x in levels.values())
        runs[key] = (levels, run)
    assert len(runs) == 25
    return runs


def figures(runs):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "axes.titlesize": 9,
                         "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white"})
    fig, axes = plt.subplots(1, 3, figsize=(6.333, 3.298))
    fig.subplots_adjust(left=.085, right=.99, bottom=.29, top=.88, wspace=.43)
    curve_rows = []
    for ax, metric, letter, label in zip(axes, METRICS, "abc", ("NSE", "KGE", "RMSE (mm/day)")):
        for approach, name, color in zip(APPROACHES, LABELS, COLORS):
            means, medians = [], []
            for level in LEVELS:
                values = [abs(runs[m, approach][0][level]["per_basin"][b][metric]
                              - runs[m, approach][0][0.0]["per_basin"][b][metric])
                          for m in MODELS for b in runs[m, approach][0][0.0]["per_basin"]]
                means.append(mean(values)); medians.append(median(values))
                curve_rows.append({"approach": approach, "metric": metric, "noise": level,
                                   "mean_absolute_change": means[-1], "median_absolute_change": medians[-1]})
            ax.plot(LEVELS, means, color=color, lw=1.5, marker="o", ms=3)
            ax.plot(LEVELS, medians, color=color, lw=1.1, linestyle="--")
        ax.set_title(f"({letter}) {label}", loc="left", fontweight="bold")
        ax.set_xlabel("Noise σ")
        ax.set_xticks((0, .1, .2, .3, .5))
        ax.set_ylim(bottom=0)
        ax.grid(alpha=.2, lw=.5)
    axes[0].set_ylabel("Absolute change from clean inputs")
    handles = [Line2D([0], [0], color=c, lw=2, label=n) for c, n in zip(COLORS, LABELS)]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5,.065),
               ncol=3, frameon=False, columnspacing=1.1, fontsize=8)
    fig.text(.5,.023,"Solid: mean; dashed: median · 5 architectures × 50 catchments",ha="center",fontsize=7.5)
    fig.savefig(OUT / "figure1.png", dpi=400)
    plt.close(fig)
    with (OUT / "figure1_data.csv").open("w",newline="") as h:
        writer=csv.DictWriter(h,fieldnames=list(curve_rows[0]));writer.writeheader();writer.writerows(curve_rows)

    fig, axes = plt.subplots(1, 2, figsize=(6.333, 3.84))
    fig.subplots_adjust(left=.16, right=.965, top=.86, bottom=.24, wspace=.19)
    for ax, metric, letter in zip(axes, ("nse", "kge"), "ab"):
        array = np.array([[runs[m,a][0][.5]["aggregate"][metric] for a in APPROACHES] for m in MODELS])
        image = ax.imshow(array, cmap="YlGnBu", vmin=.50 if metric == "nse" else .72,
                          vmax=.73 if metric == "nse" else .82, aspect="auto")
        ax.set_title(f"({letter}) Pooled {metric.upper()} at σ = 0.5", loc="left",fontweight="bold",pad=12)
        ax.set_xticks(range(5), ("Hard", "50–50", "Stack", "MoE", "None"), rotation=35, ha="right")
        ax.set_yticks(range(5), MODEL_LABELS if metric == "nse" else [""]*5)
        ax.tick_params(length=0)
        for row in range(5):
            for col in range(5):
                val=array[row,col]
                textcolor="white" if val>(.65 if metric == "nse" else .78) else "#111111"
                ax.text(col,row,f"{val:.3f}",ha="center",va="center",fontsize=7.5,color=textcolor)
            best=int(np.argmax(array[row]))
            ax.add_patch(plt.Rectangle((best-.47,row-.47),.94,.94,fill=False,edgecolor="#E69F00",lw=1.6))
        cbar=fig.colorbar(image,ax=ax,orientation="horizontal",fraction=.06,pad=.22)
        cbar.ax.tick_params(labelsize=7)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.text(.5,.025,"Higher is better · Outline: best approach within each architecture",ha="center",fontsize=7.5)
    fig.savefig(OUT / "figure2.png", dpi=400)
    plt.close(fig)


def direct_elements(node):
    return [n for n in node.childNodes if n.nodeType == n.ELEMENT_NODE]


def set_text(doc, paragraph, text, bold_prefix=None):
    first = next(iter(paragraph.getElementsByTagName("w:r")), None)
    props = None if first is None else next(iter(first.getElementsByTagName("w:rPr")), None)
    props = None if props is None else props.cloneNode(True)
    for child in list(paragraph.childNodes):
        if child.nodeName != "w:pPr":paragraph.removeChild(child)
    def add_run(value, bold=False):
        run=doc.createElement("w:r")
        if props is not None:
            rp=props.cloneNode(True)
            for child in list(rp.childNodes):
                if child.nodeName in {"w:b", "w:bCs", "w:vertAlign"}:rp.removeChild(child)
            if bold:rp.appendChild(doc.createElement("w:b"))
            run.appendChild(rp)
        t=doc.createElement("w:t");t.setAttribute("xml:space","preserve")
        t.appendChild(doc.createTextNode(value));run.appendChild(t);paragraph.appendChild(run)
        return run
    if bold_prefix:
        add_run(bold_prefix,True);add_run(text[len(bold_prefix):])
    else:add_run(text)


def break_before(doc, paragraph):
    props=next(n for n in paragraph.childNodes if n.nodeName=="w:pPr")
    marker=doc.createElement("w:pageBreakBefore")
    following=next((n for n in direct_elements(props)
                    if n.nodeName not in {"w:pStyle", "w:keepNext", "w:keepLines"}),None)
    props.insertBefore(marker,following)


def main():
    runs=load_runs();figures(runs)
    with ZipFile(SOURCE) as archive:
        parts={name:archive.read(name) for name in archive.namelist()}
    doc=minidom.parseString(parts["word/document.xml"])
    body=doc.getElementsByTagName("w:body")[0];elements=direct_elements(body)
    title_node=next(t for t in elements[0].getElementsByTagName("w:t")
                    if t.firstChild and "Structure-aware mixed precision" in t.firstChild.data)
    title_node.firstChild.data=TITLE
    keywords="Keywords (5): State space models, Complexity-aware routing, Noise robustness, Mixture of experts, Rainfall–runoff modelling"
    set_text(doc,elements[3],keywords,"Keywords (5): ")
    keyword_runs=elements[3].getElementsByTagName("w:r")
    for size in keyword_runs[1].getElementsByTagName("w:sz"):
        size.setAttribute("w:val","18")
    for size in keyword_runs[1].getElementsByTagName("w:szCs"):
        size.setAttribute("w:val","18")
    for index,text in TEXT.items():set_text(doc,elements[index],text)
    captions={13:"Figure 1 Absolute paired changes in (a) NSE, (b) KGE and (c) RMSE across noise levels; solid lines show means and dashed lines medians over 250 architecture–catchment pairs.",
              16:"Figure 2 Test (a) NSE and (b) KGE at σ = 0.5, calculated from pooled predictions within each architecture; outlined cells mark the highest score in each row."}
    for index,text in captions.items():set_text(doc,elements[index],text,text[:8])
    break_before(doc,elements[12]);break_before(doc,elements[17])
    rels=minidom.parseString(parts["word/_rels/document.xml.rels"])
    rel_by_id={r.getAttribute("Id"):r for r in rels.getElementsByTagName("Relationship")}
    for offset,(text,url) in enumerate(REFERENCES):
        if offset < 5:
            paragraph=elements[20+offset]
            rid=("rId12","rId13","rId14","rId15","rId16")[offset]
        else:
            paragraph=elements[24].cloneNode(True)
            body.insertBefore(paragraph,elements[25])
            rid=f"rId{21+offset-5}"
            relation=rels.createElement("Relationship")
            relation.setAttribute("Id",rid)
            relation.setAttribute("Type","http://schemas.openxmlformats.org/officeDocument/2006/relationships/hyperlink")
            relation.setAttribute("TargetMode","External")
            rels.documentElement.appendChild(relation)
            rel_by_id[rid]=relation
        set_text(doc,paragraph,text)
        link=doc.createElement("w:hyperlink");link.setAttribute("r:id",rid);link.setAttribute("w:history","1")
        run=paragraph.getElementsByTagName("w:r")[0].cloneNode(True)
        t=run.getElementsByTagName("w:t")[0];t.firstChild.data=url
        link.appendChild(run);paragraph.appendChild(link);rel_by_id[rid].setAttribute("Target",url)
    # Remove inherited, unrelated email destinations while retaining the visible
    # author/contact placeholders supplied in the template.
    for link in list(elements[0].getElementsByTagName("w:hyperlink")):
        for child in list(link.childNodes):link.parentNode.insertBefore(child,link)
        link.parentNode.removeChild(link)
    for rid in ("rId8","rId9"):
        rels.documentElement.removeChild(rel_by_id[rid])
    for index,description in ((12,"Noise sensitivity of NSE, KGE and RMSE"),(15,"Noisy NSE and KGE by architecture and approach")):
        for node in elements[index].getElementsByTagName("wp:docPr"):
            node.setAttribute("descr",description)
    parts["word/document.xml"]=doc.toxml(encoding="UTF-8")
    parts["word/_rels/document.xml.rels"]=rels.toxml(encoding="UTF-8")
    parts["word/media/image1.png"]=(OUT/"figure1.png").read_bytes()
    parts["word/media/image2.png"]=(OUT/"figure2.png").read_bytes()
    core=minidom.parseString(parts["docProps/core.xml"])
    for tag,value in (("dc:title",TITLE),("dc:subject","Noise robustness of Mamba rainfall–runoff models"),
                      ("dc:creator",""),("cp:lastModifiedBy","Codex"),("cp:revision","1"),
                      ("dcterms:modified",datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))):
        node=core.getElementsByTagName(tag)[0]
        for child in list(node.childNodes):node.removeChild(child)
        node.appendChild(core.createTextNode(value))
    parts["docProps/core.xml"]=core.toxml(encoding="UTF-8")
    text="\n".join(t.firstChild.data for t in doc.getElementsByTagName("w:t") if t.firstChild)
    app=minidom.parseString(parts["docProps/app.xml"])
    for tag,value in (("Words",str(len(text.split()))),("Pages","3"),("Characters",str(len(text.replace(' ','')))),("CharactersWithSpaces",str(len(text)))):
        node=app.getElementsByTagName(tag)[0];node.firstChild.data=value
    for tag in ("HLinks","HeadingPairs","TitlesOfParts"):
        for node in list(app.getElementsByTagName(tag)):node.parentNode.removeChild(node)
    parts["docProps/app.xml"]=app.toxml(encoding="UTF-8")
    with ZipFile(TARGET,"w") as archive:
        for name,value in parts.items():archive.writestr(name,value,compress_type=8)
    with ZipFile(TARGET) as archive:
        assert archive.testzip() is None
        for name in archive.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):minidom.parseString(archive.read(name))
        assert archive.read("word/styles.xml")==parts["word/styles.xml"]
        assert not any(s in text.lower() for s in ("quantisation", "202 of the", "three random seeds", "p <"))
        assert len(doc.getElementsByTagName("w:drawing"))==2
    (OUT/"abstract_text_v2.txt").write_text(text+"\n")
    audit={"template":str(SOURCE),"template_sha256":hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           "output":str(TARGET),"words":len(text.split()),"body_words":sum(len(t.split()) for t in TEXT.values()),
           "source_runs":[{"architecture":m,"approach":a,"run_id":runs[m,a][1]["run_id"]} for m in MODELS for a in APPROACHES],
           "format":"Original OOXML styles, section geometry, title table, author placeholders and drawing dimensions preserved; new text, references and figures.",
           "limitations":"One seed; synthetic Gaussian noise; fixed-width, unequal parameter counts; temporal evaluation within the same 50 catchments."}
    audit["display_labels"]={key:label for key,label in zip(MODELS,MODEL_LABELS)}
    audit["revision"]="Descriptive Wave-SSM label with PINNMamba attribution; explicit distinction between final KGE and KGE stability."
    (OUT/"document_audit_v2.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(TARGET);print("Words:",audit["words"],"Body:",audit["body_words"])


if __name__=="__main__":main()
