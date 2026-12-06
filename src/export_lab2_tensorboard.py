"""Re-export measured Lab2 histories to a new TensorBoard session; never train."""
from pathlib import Path
from datetime import datetime
import json,csv
from torch.utils.tensorboard import SummaryWriter
from PIL import Image
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def main():
 target=ROOT/'outputs/tensorboard_current'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
 groups=[('CPU_1epoch',ROOT/'outputs/runs',['E1_vgg16','E2_densenet121','E3_learning_rate','E4_batch_size','E5_cpu_1epoch']),('Colab_10epochs',ROOT/'outputs/colab_10epochs',['vgg16','densenet121'])]
 for group,base,names in groups:
  for name in names:
   path=base/name/'history.csv'
   with path.open(encoding='utf-8-sig') as f: rows=list(csv.DictReader(f))
   with SummaryWriter(str(target/group/name)) as w:
    w.add_text('Provenance',f'Historical metrics re-exported from {path.relative_to(ROOT)}; not live training or original Colab events',0)
    for row in rows:
     e=int(row['epoch'])
     for split in ['train','val']:
      for metric,tag in [('loss','Loss'),('accuracy','Accuracy')]: w.add_scalar(f'{tag}/{split}',float(row[f'{split}_{metric}']),e)
     w.add_scalar('Gap/accuracy_pp',100*(float(row['train_accuracy'])-float(row['val_accuracy'])),e)
     w.add_scalar('Gap/loss',float(row['val_loss'])-float(row['train_loss']),e)
    print(group,name,len(rows),'epochs')
 with SummaryWriter(str(target/'Colab_10epochs/Evaluation_densenet121')) as w:
  m=json.loads((ROOT/'outputs/colab_10epochs/test_metrics.json').read_text())
  w.add_text('Provenance',m['source'],0)
  for k in ['loss','accuracy','precision_weighted','recall_weighted','f1_weighted']: w.add_scalar('Test/'+k,m[k],4)
  pic=ROOT/'outputs/colab_10epochs/confusion_matrix.png'
  if pic.exists(): w.add_image('Test/confusion_matrix_saved_output',np.asarray(Image.open(pic).convert('RGB')),4,dataformats='HWC')
 print('TensorBoard session:',target)
 return target
if __name__=='__main__': main()
