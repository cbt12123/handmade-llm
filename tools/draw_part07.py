"""Draw the editable-source deployment overview used by chapter 36."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams['font.sans-serif']=['Microsoft YaHei','Noto Sans CJK SC','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(figsize=(12,5.5))
fig.patch.set_facecolor('#f5f8fc');ax.set_facecolor('#f5f8fc')
ax.set_xlim(0,12);ax.set_ylim(0,5.5);ax.axis('off')
def box(x,y,w,h,text,color):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.08',facecolor=color,edgecolor='none'))
    ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=12,color='white')
def arrow(x,y,xx,yy):
    ax.annotate('',(xx,yy),(x,y),arrowprops={'arrowstyle':'->','color':'#52647a','lw':1.8})
ax.text(.3,5.05,'同一个 BGE 模型，两条服务化路线',fontsize=20,weight='bold',color='#18314d')
box(.3,2.1,2,1,'固定权重与输入约定\nCLS + L2归一化','#294568')
for y,color,labels in [(3.5,'#157b9b',['ONNX','TensorRT engine','Triton Inference Server']),
                       (1,'#b05f36',['TensorFlow','SavedModel','TensorFlow Serving'])]:
    for (x,w),label in zip([(3,1.8),(5.5,2),(8.2,3)],labels):box(x,y,w,.8,label,color)
    arrow(4.9,y+.4,5.4,y+.4);arrow(7.6,y+.4,8.1,y+.4)
arrow(2.4,2.9,2.9,3.9);arrow(2.4,2.3,2.9,1.4)
ax.text(6.6,2.65,'共同验收：向量误差 · 检索质量 · 请求延迟 · 吞吐量',ha='center',fontsize=12,color='#294568')
ax.text(.3,.3,'CPU：分词与应用逻辑     GPU：模型执行     服务层：接口、版本与调度',fontsize=12,color='#52647a')
fig.savefig(Path(__file__).resolve().parents[1]/'images/part07-embedding-routes.png',dpi=160,bbox_inches='tight')
plt.close(fig)
