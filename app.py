import json
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

BASE=Path(__file__).resolve().parent; PROJECT=BASE/'MTech Project'; OUT=PROJECT/'outputs'
st.set_page_config(page_title='Multimodal GSE Prediction System',page_icon='🧠',layout='wide')
st.markdown('''<style>.main{background:#f6f8fc}.block-container{padding-top:1.2rem}.hero{padding:1.25rem 1.5rem;border-radius:18px;background:linear-gradient(135deg,#17324d,#315c7d);color:white;margin-bottom:1rem}.hero h1{margin:0;font-size:2rem}.hero p{margin:.35rem 0 0;opacity:.9}.card{background:white;padding:1rem;border-radius:14px;border:1px solid #e6eaf0}</style>''',unsafe_allow_html=True)
@st.cache_data
def csv():
 p=OUT/'text_clean.csv'; return pd.read_csv(p,low_memory=False) if p.exists() else pd.DataFrame()
@st.cache_data
def js(n):
 p=OUT/n
 return json.loads(p.read_text()) if p.exists() else {}
df=csv(); m3=js('module3_metrics_v2.json'); m4=js('module4_metrics.json')
def pct(x): return f'{x*100:.2f}%'
st.markdown('<div class="hero"><h1>Multimodal GSE Prediction System</h1><p>M.Tech Project Dashboard • Text + Facial/Image Features • Adaptive Multimodal Fusion</p></div>',unsafe_allow_html=True)
with st.sidebar:
 st.markdown('## Navigation')
 page=st.radio('Select Module',['🏠 Dashboard','1️⃣ Module 1 — Preprocessing','2️⃣ Module 2 — Feature Selection','3️⃣ Module 3 — Multimodal Fusion','4️⃣ Module 4 — Adaptive Fusion','ℹ️ About Project'],label_visibility='collapsed')
 st.divider(); st.caption('M.Tech Project UI')
if page=='🏠 Dashboard':
 st.subheader('Project Overview'); st.write('Use the left navigation to open each module. Results, tables and graphs are loaded from the supplied project outputs.')
 labels=df['gse_label'].value_counts() if 'gse_label' in df.columns else pd.Series(dtype=int); faces=int(df['face_detected'].fillna(False).astype(bool).sum()) if 'face_detected' in df.columns else 0
 best=max([m.get('accuracy',0) for m in m4.get('models',[])],default=0)
 c=st.columns(4); c[0].metric('Records',f'{len(df):,}'); c[1].metric('Face Detected',f'{faces:,}'); c[2].metric('GSE Classes',str(len(labels))); c[3].metric('Best Module 4 Accuracy',pct(best))
 st.markdown('### Four-Module Workflow'); st.dataframe(pd.DataFrame({'Module':['Module 1','Module 2','Module 3','Module 4'],'Stage':['Data Preprocessing','Feature Extraction & PSO Selection','Multimodal Fusion & Stacking','Adaptive Fusion & Model Optimization'],'Output':['Cleaned multimodal data','Selected text/image features','Fused classifier results','Model comparison & adaptive weighting']}),use_container_width=True,hide_index=True)
 if not labels.empty: st.plotly_chart(px.bar(x=labels.index,y=labels.values,labels={'x':'GSE Label','y':'Records'},title='GSE Class Distribution'),use_container_width=True)
elif page.startswith('1️⃣'):
 st.subheader('Module 1 — Data Preprocessing'); st.write('Preparation of text, emoji/sticker information and facial/image data.')
 if df.empty: st.error('text_clean.csv not found.')
 else:
  faces=int(df['face_detected'].fillna(False).astype(bool).sum()) if 'face_detected' in df.columns else 0
  c=st.columns(4); c[0].metric('Total Records',f'{len(df):,}'); c[1].metric('Text/Data Columns',str(len(df.columns))); c[2].metric('Face Detected',f'{faces:,}');
  if 'gse_score' in df.columns:
   gse_score=pd.to_numeric(df['gse_score'],errors='coerce'); avg_gse=gse_score.mean()
   c[3].metric('Avg. GSE Score',f'{avg_gse:.2f}' if pd.notna(avg_gse) else '—')
  else:
   c[3].metric('Avg. GSE Score','—')
  st.markdown('### Preprocessing Pipeline'); st.dataframe(pd.DataFrame({'Stage':['Text Cleaning','Language Filtering','Emoji / Sticker Processing','GSE Scoring','Face Detection','Image Enhancement / Resize'],'Status':['Completed']*6,'Description':['URLs, mentions, hashtags and non-printable characters handled.','English-language filtering applied.','Emoji sentiment, sticker intent and tone signals extracted.','GSE score and Low / Medium / High label generated.','OpenCV face detection applied.','Processed facial images prepared at 224 × 224.']}),use_container_width=True,hide_index=True)

  # Prepare Module 1 chart data locally so it is always defined.
  labels = df['gse_label'].value_counts() if 'gse_label' in df.columns else pd.Series(dtype=int)
  a,b=st.columns(2)
  if not labels.empty:
      a.plotly_chart(
          px.bar(x=labels.index,y=labels.values,
                 labels={'x':'GSE Label','y':'Count'},
                 title='GSE Label Distribution'),
          use_container_width=True
      )
  else:
      a.info('GSE label data is not available.')
  if 'tone_score' in df.columns:
      tone = pd.to_numeric(df['tone_score'], errors='coerce').dropna()
      if not tone.empty:
          b.plotly_chart(
              px.histogram(x=tone,nbins=30,title='Tone Score Distribution'),
              use_container_width=True
          )
      else:
          b.info('Tone score data is not available.')
  else:
      b.info('Tone score column is not available.')
  cols=[x for x in ['user_id','text_clean','emoji_text','tone_score','gse_score','gse_label','face_detected','img_brightness','img_contrast'] if x in df]; st.markdown('### Processed Data Preview'); st.dataframe(df[cols].head(100),use_container_width=True,height=360)
elif page.startswith('2️⃣'):
 st.subheader('Module 2 — Multimodal Feature Extraction & PSO Feature Selection'); st.write('Text and image/facial features are extracted, followed by PSO-based feature selection.')
 names=OUT/'module2_selected_feature_names.txt'; selected=[x.strip() for x in names.read_text().splitlines() if x.strip()] if names.exists() else []
 c=st.columns(4); c[0].metric('Raw Feature File','Available' if (OUT/'module2_features_raw.parquet').exists() else 'Missing'); c[1].metric('Selected Feature File','Available' if (OUT/'module2_features_selected.parquet').exists() else 'Missing'); c[2].metric('Selected Features',str(len(selected))); c[3].metric('Modalities','Text + Image')
 st.markdown('### Feature Selection Summary'); st.dataframe(pd.DataFrame({'Feature Group':['Text','Image / Facial','Total Selected'],'Selected Count':[4,7,11],'Examples':['NRC emotion / BERT / LIWC-derived signals','Eye ratios + DeepFace facial emotion features','11 features retained for multimodal fusion']}),use_container_width=True,hide_index=True)
 st.markdown('### PSO-Selected Features'); st.dataframe(pd.DataFrame({'No.':range(1,len(selected)+1),'Selected Feature':selected,'Modality':['Text' if x.lower().startswith(('nrc_','bert_','liwc_')) else 'Image / Facial' for x in selected]}),use_container_width=True,hide_index=True)
 st.plotly_chart(px.bar(x=['Text','Image / Facial'],y=[4,7],labels={'x':'Modality','y':'Selected Features'},title='Selected Features by Modality'),use_container_width=True)
elif page.startswith('3️⃣'):
 st.subheader('Module 3 — Multimodal Fusion & Stacking'); st.write('Text and image features are transformed, fused and evaluated using a stacking ensemble.')
 acc=m3.get('stacking_accuracy',0); fc=m3.get('feature_counts',{}); report=m3.get('classification_report',{}); cm=m3.get('confusion_matrix',[])
 c=st.columns(4); c[0].metric('Stacking Accuracy',pct(acc)); c[1].metric('Text Features',str(fc.get('text_cols',0))); c[2].metric('Image Features',str(fc.get('img_cols',0))); c[3].metric('Fused Dimension',str(fc.get('fused_dim',0)))
 a,b=st.columns(2); rows=[{'Class':k,'Precision':report[k]['precision'],'Recall':report[k]['recall'],'F1':report[k]['f1-score']} for k in ['High','Low','Medium'] if k in report]; a.plotly_chart(px.bar(pd.DataFrame(rows),x='Class',y=['Precision','Recall','F1'],barmode='group',title='Classification Performance by Class'),use_container_width=True)
 if cm:
  fig=go.Figure(go.Heatmap(z=cm,x=['High','Low','Medium'],y=['High','Low','Medium'],text=cm,texttemplate='%{text}',colorscale='Blues')); fig.update_layout(title='Confusion Matrix',xaxis_title='Predicted',yaxis_title='Actual'); b.plotly_chart(fig,use_container_width=True)
 st.markdown('### Classification Report'); rows=[]
 for k in ['High','Low','Medium','macro avg','weighted avg']:
  if k in report: r=report[k]; rows.append({'Class':k,'Precision':r.get('precision'),'Recall':r.get('recall'),'F1 Score':r.get('f1-score'),'Support':int(r.get('support',0))})
 st.dataframe(pd.DataFrame(rows),use_container_width=True,hide_index=True)
elif page.startswith('4️⃣'):
 st.subheader('Module 4 — Adaptive Multimodal Fusion & Model Optimization'); st.write('Adaptive modality weighting is combined with optimized classifiers and ensemble learning.')
 models=m4.get('models',[]); weights=m4.get('adaptive_weighting',{}).get('example_weights',{}); best=max(models,key=lambda x:x.get('accuracy',0),default={})
 c=st.columns(4); c[0].metric('Best Model',best.get('name','—')); c[1].metric('Best Accuracy',pct(best.get('accuracy',0))); c[2].metric('Text Features',str(m4.get('feature_counts',{}).get('text_cols',0))); c[3].metric('Image Features',str(m4.get('feature_counts',{}).get('img_cols',0)))
 comp=pd.DataFrame([{'Model':m['name'],'Accuracy':m['accuracy'],'Precision (Macro)':m['precision_macro'],'Recall (Macro)':m['recall_macro'],'F1 (Macro)':m['f1_macro']} for m in models]); disp=comp.copy()
 for col in disp.columns[1:]: disp[col]=(disp[col]*100).round(2).astype(str)+'%'
 st.markdown('### Model Comparison'); st.dataframe(disp,use_container_width=True,hide_index=True); st.plotly_chart(px.bar(comp,x='Model',y='Accuracy',text_auto='.2%',title='Model Accuracy Comparison'),use_container_width=True); st.plotly_chart(px.bar(comp,x='Model',y=['Precision (Macro)','Recall (Macro)','F1 (Macro)'],barmode='group',title='Precision / Recall / F1 Comparison'),use_container_width=True)
 st.markdown('### Adaptive Modality Weighting'); w=pd.DataFrame([{'Condition':'Balanced','Text Weight':weights.get('balanced',[.6,.6])[0],'Image Weight':weights.get('balanced',[.6,.6])[1]},{'Condition':'Text Missing','Text Weight':weights.get('text_missing',[.2,1])[0],'Image Weight':weights.get('text_missing',[.2,1])[1]},{'Condition':'Image Missing','Text Weight':weights.get('img_missing',[1,.2])[0],'Image Weight':weights.get('img_missing',[1,.2])[1]}]); st.dataframe(w,use_container_width=True,hide_index=True); st.plotly_chart(px.bar(w,x='Condition',y=['Text Weight','Image Weight'],barmode='group',title='Adaptive Modality Weights'),use_container_width=True)
else:
 st.subheader('About the Project'); st.markdown('''### Multimodal GSE Prediction System\n\n**Module 1:** Data preprocessing — text cleaning, emoji/sticker processing, GSE scoring and image preprocessing.\n\n**Module 2:** Feature extraction & PSO selection — text and facial/image features with a compact selected feature set.\n\n**Module 3:** Multimodal fusion & stacking — fused representations and classifier evaluation.\n\n**Module 4:** Adaptive multimodal fusion & optimization — adaptive modality weighting and model comparison.\n\nThe dashboard reads the existing project outputs and is intended for M.Tech demonstration, result analysis and viva presentation.''')
