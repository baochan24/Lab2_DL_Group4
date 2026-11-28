"""Visual analysis for Lab 2. Charts use measured artifacts only."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def _finish(fig, title):
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout(rect=(0,0,1,.94))
    plt.show()

def monitoring_charts(histories):
    for name, h in histories.items():
        h = pd.DataFrame(h).sort_values("epoch")
        if h.empty: continue
        best = h.sort_values(["val_accuracy","val_loss","epoch"], ascending=[False,True,True]).iloc[0]
        fig, ax = plt.subplots(2,2,figsize=(12,7))
        for a, metric, scale in [(ax[0,0],"loss",1),(ax[0,1],"accuracy",100)]:
            for split in ["train","val"]:
                a.plot(h.epoch,h[f"{split}_{metric}"]*scale,"o-",label=split)
            a.axvline(best.epoch,ls=":",color="gray",label="Best val epoch")
            a.set_ylabel("Accuracy (%)" if scale==100 else "Cross entropy")
            a.legend()
        ax[1,0].plot(h.epoch,100*(h.train_accuracy-h.val_accuracy),"o-")
        ax[1,0].set_ylabel("Train − val (pp)")
        ax[1,1].plot(h.epoch,h.val_loss-h.train_loss,"o-")
        ax[1,1].set_ylabel("Val − train loss")
        for a in ax[1]: a.axhline(0,color="gray",ls=":")
        for a in ax.flat:
            a.set_xlabel("Epoch"); a.set_xticks(h.epoch.unique()); a.grid(alpha=.2)
        _finish(fig,f"{name} | {len(h)} measured epoch(s)")
        print(f"Best observed epoch: {int(best.epoch)}; val accuracy: {best.val_accuracy:.2%}")
        if len(h)<3: print("Chưa đủ lịch sử để đánh giá xu hướng hội tụ/overfitting.")

def comparison_charts(summary):
    s=summary.dropna(subset=["best_val_accuracy","best_val_loss"]).copy()
    s=s[s.experiment_name.isin(["E1_vgg16","E2_densenet121","E3_learning_rate","E4_batch_size","E5_cpu_1epoch"])]
    if s.empty: return
    labels=s.experiment_name.str.split("_").str[0]
    fig,ax=plt.subplots(1,3,figsize=(15,4))
    for a,values,title in [(ax[0],100*s.best_val_accuracy,"Validation accuracy (%)"),(ax[1],s.best_val_loss,"Validation loss"),(ax[2],s.training_time_sec/60,"Training time (min)")]:
        bars=a.bar(labels,values); a.bar_label(bars,fmt="%.2f",fontsize=8); a.set_title(title); a.set_ylim(bottom=0); a.margins(y=.18)
    _finish(fig,"E1–E5 | compare measured runs; check epoch budgets")
    fig,ax=plt.subplots(figsize=(8,4))
    ax.scatter(s.training_time_sec/60,100*s.best_val_accuracy,s=65)
    for x,y,label in zip(s.training_time_sec/60,100*s.best_val_accuracy,labels): ax.annotate(label,(x,y),xytext=(5,5),textcoords="offset points")
    ax.set(xlabel="Training time (min)",ylabel="Validation accuracy (%)"); ax.grid(alpha=.2)
    _finish(fig,"Accuracy vs training cost")
    r=s.set_index("experiment_name")
    pairs=[("Architecture","E2_densenet121","E1_vgg16"),("Lower LR","E3_learning_rate","E2_densenet121"),("Larger batch","E4_batch_size","E2_densenet121"),("Fine-tuning","E5_cpu_1epoch","E3_learning_rate")]
    deltas=[(label,100*(r.loc[b,"best_val_accuracy"]-r.loc[a,"best_val_accuracy"])) for label,b,a in pairs if a in r.index and b in r.index and r.loc[a,"epochs"]==r.loc[b,"epochs"]]
    if deltas:
        fig,ax=plt.subplots(figsize=(8,4)); names,vals=zip(*deltas)
        bars=ax.barh(names,vals,color=["#2474a6" if v>=0 else "#c46b35" for v in vals]); ax.bar_label(bars,fmt="%+.2f",padding=3); ax.axvline(0,color="gray"); ax.margins(x=.25); ax.set_xlabel("Validation accuracy change (pp)")
        _finish(fig,"Controlled comparisons | descriptive, not causal proof")

def test_charts(best, metrics):
    if not all(k in metrics for k in ["accuracy","precision","recall","f1_score","test_loss"]): print("Missing measured test metrics"); return
    fig,ax=plt.subplots(1,3,figsize=(14,4))
    for a,labels,vals,title in [(ax[0],["Validation","Test"],[100*best["best_val_accuracy"],100*metrics["accuracy"]],"Accuracy (%)"),(ax[1],["Validation","Test"],[best["best_val_loss"],metrics["test_loss"]],"Cross entropy"),(ax[2],["Precision","Recall","F1"],[100*metrics[k] for k in ["precision","recall","f1_score"]],"Weighted metrics (%)")]:
        bars=a.bar(labels,vals); a.bar_label(bars,fmt="%.2f"); a.set_title(title); a.set_ylim(bottom=0); a.margins(y=.18)
    _finish(fig,"Selected checkpoint | measured validation and test")

def class_charts(y_true,y_pred,classes):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    ids=list(range(len(classes)))
    cm=confusion_matrix(y_true,y_pred,labels=ids)
    norm=np.divide(cm,cm.sum(axis=1,keepdims=True),out=np.zeros_like(cm,dtype=float),where=cm.sum(axis=1,keepdims=True)!=0)*100
    fig,axes=plt.subplots(1,2,figsize=(15,6))
    for a,m,title,fmt in [(axes[0],cm,"Counts","d"),(axes[1],norm,"Row normalized (%)",".1f")]:
        im=a.imshow(m,cmap="Blues"); fig.colorbar(im,ax=a,fraction=.046)
        a.set(xticks=ids,yticks=ids,xticklabels=classes,yticklabels=classes,xlabel="Predicted",ylabel="Actual",title=title)
        a.tick_params(axis="x",rotation=45)
        for i in ids:
            for j in ids: a.text(j,i,format(m[i,j],fmt),ha="center",va="center",fontsize=7,color="white" if m[i,j]>m.max()/2 else "black")
    _finish(fig,"Confusion matrix | actual predictions")
    p,r,f,s=precision_recall_fscore_support(y_true,y_pred,labels=ids,zero_division=0)
    table=pd.DataFrame({"class":classes,"precision":p,"recall":r,"f1":f,"support":s})
    a=table.set_index("class")[["precision","recall","f1"]].mul(100).plot.bar(figsize=(12,4))
    a.set_ylabel("Percent"); a.set_ylim(0,110); a.tick_params(axis="x",rotation=35)
    _finish(a.figure,"Per-class performance")
    print("Macro F1:",f.mean())
    return table
