from pathlib import Path
import streamlit as st
from main import SignRetriever

st.set_page_config(page_title='Noor AI | Text to Sign', page_icon='🤟', layout='wide')
st.markdown('''<style>
.block-container {max-width:1100px;padding-top:2rem;padding-bottom:3rem}
.hero {background:linear-gradient(115deg,#102b42,#146b70);padding:32px;border-radius:20px;color:white;margin-bottom:24px}
.hero h1 {color:white;font-size:2.5rem;margin:0}.hero p{color:#d5efee;margin:8px 0 0}
textarea {unicode-bidi:plaintext;text-align:start;font-size:20px!important}
[data-testid="stMetric"] {border:1px solid #82939b55;border-radius:14px;padding:12px}
</style><div class="hero"><small>NOOR AI &nbsp; / &nbsp; ACCESSIBILITY</small><h1>Text to Sign</h1><p>Arabic & English → American Sign Language (ASL)</p><p dir="rtl">حوّل النص إلى فيديوهات لغة الإشارة الأمريكية</p></div>''', unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def get_engine(semantic):
    return SignRetriever(semantic=semantic)

with st.sidebar:
    st.header('Noor AI')
    st.caption('Text-to-ASL video retrieval · WLASL')
    semantic=st.toggle('Semantic search | البحث الدلالي',value=True)
    st.caption('يستخدم MiniLM عند عدم وجود مطابقة مباشرة.')
    if st.button('Refresh dataset / تحديث الداتا'):
        get_engine.clear(); st.session_state.pop('result',None); st.rerun()
    st.info('النظام يسترجع إشارات منفردة، وليس ترجمة نحوية كاملة للغة الإشارة.')
try:
    engine=get_engine(semantic)
except (FileNotFoundError,ValueError) as exc:
    st.error(str(exc)); st.stop()
cols=st.columns(3)
cols[0].metric('Available signs',len(engine.signs))
cols[1].metric('Arabic mappings',sum(bool(x.get('meaning')) for x in engine.signs.values()))
cols[2].metric('Language','ASL')
if 'query' not in st.session_state: st.session_state.query=''
def example(text):
    st.session_state.query=text
    st.session_state.pop('result',None)
st.subheader('أدخل النص | Enter text')
for col, text in zip(st.columns(4),['تفاحة','بدي أشرب مي','أريد أن أشرب الماء','want to drink water']):
    col.button(text,on_click=example,args=(text,),use_container_width=True)
with st.form('lookup'):
    query=st.text_area('Arabic / English',key='query',height=120,placeholder='اكتب النص هنا... / Type your text here...',max_chars=500)
    submitted=st.form_submit_button('استرجاع الإشارات · Find signs',type='primary',use_container_width=True)
if submitted:
    st.session_state.pop('result',None)
    if not query.strip(): st.warning('أدخل نصًا أولًا.')
    else:
        try:
            with st.spinner('Searching signs… قد يتم تحميل المودل في أول بحث دلالي'):
                st.session_state.result=engine.lookup(query)
            st.session_state.clip_index=0
            st.session_state.variant=0
        except Exception as exc:
            st.error(f'Lookup failed: {exc}')
            st.caption('تأكد من تثبيت المكتبات والاتصال بالإنترنت عند تحميل المودل لأول مرة.')
result=st.session_state.get('result')
if result:
    items=result['items']; missing=result['missing_units']
    st.divider(); st.subheader('النتائج | Results')
    if result['status']=='complete': st.success('Complete · تم العثور على الإشارات المطلوبة')
    elif items: st.warning('Partial · بعض الكلمات غير مدعومة')
    else: st.warning('Unsupported · لم يتم العثور على إشارات')
    if missing: st.write('الكلمات غير المطابقة:', '، '.join(missing))
    if items:
        st.write(' ** → ** '.join(item['gloss'] for item in items))
        def move(delta):
            st.session_state.clip_index+=delta; st.session_state.variant=0
        idx=min(st.session_state.get('clip_index',0),len(items)-1)
        left, right=st.columns([1.45,1])
        item=items[idx]; paths=[item['video'],*item['alternatives']]
        with left:
            st.caption(f'SIGN {idx+1} / {len(items)}')
            st.subheader(item['gloss'].upper())
            variant=st.selectbox('Video version | نسخة الإشارة',range(len(paths)),format_func=lambda n:f'Video {n+1}',key='variant')
            path=Path(paths[variant])
            if path.is_file(): st.video(str(path),autoplay=True)
            else: st.error('Video file missing')
            prev,nxt=st.columns(2)
            prev.button('← Previous',disabled=idx==0,on_click=move,args=(-1,),use_container_width=True)
            nxt.button('Next →',disabled=idx==len(items)-1,on_click=move,args=(1,),use_container_width=True)
        with right:
            st.markdown('**Sign sequence | ترتيب الإشارات**')
            def jump(i):
                st.session_state.clip_index=i; st.session_state.variant=0
            for i,x in enumerate(items):
                st.button(f'{i+1:02d} · {x["gloss"]} — {x["source_text"]}',key=f'jump{i}',on_click=jump,args=(i,),type='primary' if i==idx else 'secondary',use_container_width=True)
            st.caption(f'Method: {item["method"]} · Alternatives: {len(paths)-1}')
            if item['score'] is not None: st.caption(f'Cosine similarity: {item["score"]:.3f}')
    with st.expander('Technical output / JSON'):
        st.json(result)
