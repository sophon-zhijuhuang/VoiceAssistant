import requests
import json,os,sys
import gradio as gr
import websockets
import numpy as np
import asyncio
import SILK2.Tools.logger as Logger
from scipy.signal import resample
from urllib.parse import quote
import base64

sys.stdout.reconfigure(encoding="utf-8")

API_KEY = os.environ.get("SOPHNET_API_KEY")
BASE_URL = "https://www.sophnet.com/api/open-apis/v1"
url = f"{BASE_URL}/chat/completions"
headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}

def load_config():
    with open("config.json", "r") as f:
        config_temp = json.load(f)
    return config_temp

def save_config(config_temp):
    with open("config.json", "w") as f:
        json.dump(config_temp, f, indent=4)


config = load_config()

class ASRClient:
    def __init__(self, audio_bytes=None, project_id=None, easyllm_id=None, orig_sr=16000):
        self.project_id = project_id
        self.easyllm_id = easyllm_id
        self.base_url = "wss://www.sophnet.com"
        self.apikey = os.environ.get("SOPHNET_API_KEY")
        self.url = f"{self.base_url}/api/open-apis/projects/{self.project_id}/easyllms/stream-speech"
    
        self.logger = Logger.Log(name="ASRClient", log_level="INFO")
        self.audio_bytes = audio_bytes
        self.orig_sr = orig_sr
        self.format = "wav"
        self.sample_rate = 16000  # 只在ASR接口时才resample
        self.results = []

    def load_int16_bytes_to_fp32_numpy(self, input):
        middle_data = np.frombuffer(input, dtype=np.int16)
        middle_data = np.asarray(middle_data)
        if middle_data.dtype.kind not in "iu":
            raise TypeError("'middle_data' must be an array of integers")
        dtype = np.dtype("float32")
        if dtype.kind != "f":
            raise TypeError("'dtype' must be a floating point type")

        i = np.iinfo(middle_data.dtype)
        abs_max = 2 ** (i.bits - 1)
        offset = i.min + abs_max
        array = np.frombuffer((middle_data.astype(dtype) - offset) / abs_max, dtype=np.float32)
        return array
    
    def load_fp32_numpy_to_int16_bytes(self, input):
        i = np.iinfo(np.int16)
        abs_max = 2 ** (i.bits - 1)
        offset = i.min + abs_max
        array = input * abs_max + offset
        array = array.astype(np.int16)
        return array.tobytes()

    def resample_audio(self, audio_data, input_sample_rate):
            """
            将音频数据从一个采样率转换到另一个采样率
            :param audio_data: 原始音频数据
            :param input_sample_rate: 原始音频的采样率
            :return: 转换后的音频数据
            """
            # 计算需要的新长度
            new_length = len(audio_data) * self.sample_rate // input_sample_rate
            # 使用scipy.signal.resample进行重采样
            new_data = resample(audio_data, new_length)
            return new_data

    def build_ws_url(self):
        params = {
            "easyllm_id": self.easyllm_id,
            "apikey": self.apikey,
            "format": self.format,
            "sample_rate": self.sample_rate,
            "heartbeat": True
        }
        query = "&".join(f"{k}={quote(str(v))}" for k, v in params.items())
        return f"{self.url}?{query}"

    async def handle_message(self, message, ws):
        try:
            if isinstance(message, str):
                data = json.loads(message)
                self.logger.debug(f"{Logger.file_lineno()} {data}") 
                if "text" in data:
                    text = data['text']
                    is_sentence_end = data.get('is_sentence_end', False)
                    self.results.append(f"{text}")
                    if is_sentence_end:
                        self.process_time = (self.end_result_time-self.end_data_time)*1000
                        self.logger.info(f"{Logger.file_lineno()} recv : {data}, audio len: {self.audio_time:.2f} ms, time use: {self.process_time:.2f} ms")

        except Exception as e:
            pass

    async def send_audio(self):
        ws_url = self.build_ws_url()
        self.logger.info(f"{Logger.file_lineno()} Connecting to: {ws_url.split('?')[0]}")
        try:
            async with websockets.connect(ws_url) as ws:

                first_resp = await ws.recv()
                await self.handle_message(first_resp, ws)

                chunk_size = 3200
                split_chunk_size = chunk_size*2
                total_sent = 0
              
                self.audio_bytes = bytes(self.audio_bytes) 

                message_arr = self.load_int16_bytes_to_fp32_numpy(self.audio_bytes)
                if self.sample_rate != self.orig_sr:
                    self.logger.info(f"{Logger.file_lineno()} input audio data fs {self.orig_sr} not equal to target fs {self.sample_rate}, rasample it")
                    message_arr = self.resample_audio(message_arr, self.orig_sr)
                    self.audio_bytes = self.load_fp32_numpy_to_int16_bytes(message_arr)

                data_len = len(self.audio_bytes)
                self.logger.info(f"{Logger.file_lineno()} sample rate: {self.orig_sr}")

                for i in range(0, data_len, split_chunk_size):
                    end_value = i+split_chunk_size
                    if end_value > data_len:
                        end_value = data_len
                    self.logger.debug(f"{Logger.file_lineno()} data_len: {data_len}: {end_value}")
                    await ws.send(self.audio_bytes[i: end_value])
                    total_sent += chunk_size
                
                self.audio_time = data_len*1000/self.sample_rate/2 
                
                await ws.send("BYE")
                self.logger.info(f"{Logger.file_lineno()} 音频发送完毕 | 共 {total_sent} 字节 | 已发送关闭指令")
                while True:
                    try:
                        resp = await asyncio.wait_for(ws.recv(), timeout=60.0)
                        await self.handle_message(resp,ws)
                    except asyncio.TimeoutError:
                        self.logger.warning(f"{Logger.file_lineno()} TimeoutError")
                        break
        except websockets.exceptions.ConnectionClosedOK:
            self.logger.info(f"{Logger.file_lineno()} 正常连接关闭")
        except Exception as e:
            gr.Warning(f"{type(e).__name__}: {e}")
            self.logger.info(f"{Logger.file_lineno()} {type(e).__name__}: {e}")
            self.logger.debug(f"{Logger.file_lineno()} {str(e)}",exc_info=True)

    async def run(self):
        self.results = []
        await self.send_audio()
        return self.results

class TTSClient:
    def __init__(self, 
                 projectId, 
                 easyllmId,
                 format = "mp3",
                 speechRate = 1.0, 
                 sampleRate = 16000,
                 model="cosyvoice-v2", 
                 voice="speech:wanwan:4d3c9d30",
                 stream=True):
        self.logger = Logger.Log(name="TTSClient", log_level="INFO")
        self.logger.info(f"{Logger.file_lineno()} Start TTSClient")
        self.project_id = projectId
        self.easyllm_id = easyllmId
        self.base_url = "https://www.sophnet.com"
        self.apikey = os.environ.get("SOPHNET_API_KEY")
        self.speechRate = speechRate
        self.model = model
        self.voice = voice
       
        if stream:
            self.url = f"{self.base_url}/api/open-apis/projects/{self.project_id}/easyllms/voice/synthesize-audio-stream"
        else:
            self.url = f"{self.base_url}/api/open-apis/projects/{self.project_id}/easyllms/voice/synthesize-audio"

        self.stream = stream
        self.logger.info(f"{Logger.file_lineno()} url: {self.url}")
        self.headers = {
            'Content-Type': 'application/json',
            'Authorization': 'Bearer ' + self.apikey,
        }

        self.format = format.lower()
        sampleRate = int(sampleRate)
        self.sampleRate = sampleRate
        if format.upper() == "WAV":
            self.bitRate = "16bit"
        elif format.upper() == "MP3":
            if sampleRate == 8000 or sampleRate == 16000:
                self.bitRate = "128kbps"
            else:
                self.bitRate = "256kbps"
        else:
            self.bitRate = "16bit"
    
    def stream_audio(self,text):
        payload = json.dumps({
            "easyllm_id": self.easyllm_id,
            "text": [
                text,
            ],
            "synthesis_param": {
                "model": self.model,
                "voice": self.voice,
                "format": f"{self.format.upper()}_{self.sampleRate}HZ_MONO_{self.bitRate.upper()}",
                "volume": 100,
                "speechRate": self.speechRate,
                "pitchRate": 1
            }
        })
        self.logger.info(f"{Logger.file_lineno()} stream_audio start: url={self.url}")
        response = requests.request("POST", self.url, headers=self.headers, data=payload, stream=self.stream)
        response.raise_for_status()  # 如果状态码不是2xx，会抛出异常
        if self.stream:
            for chunk in response.iter_lines():
                if chunk:
                    try:
                        # 兼容 data: 前缀
                        if chunk.startswith(b"data:"):
                            chunk = chunk[5:]
                        obj = json.loads(chunk)
                        frame = obj.get("audioFrame")
                        if frame:
                            audio_bytes = base64.b64decode(frame)
                            yield audio_bytes
                    except Exception as e:
                        self.logger.error(f"解析音频帧失败: {e}")
        else:
            yield response.content

def process_audio(audio, project_id, easyllm_id):
    if audio is None:
        gr.Warning("请先录音或传入音频文件!!!!")
        return "没有音频输入","","","",""
    sample_rate, data = audio
    client = ASRClient(
        audio_bytes=data,
        orig_sr=sample_rate,
        project_id=project_id,
        easyllm_id=easyllm_id,
    )
    results = asyncio.run(client.run())
    if results:
        return "\n".join(results)
    else:
        return None

def stream_llm(audio, asr_project_id, asr_easyllm_id, history, system_prompt, history_len):
    # history: List[List[str, str]] 形如 [[user, assistant], ...]
    # 目标：将流式token不断拼到 partial_message，并在每个增量处返回(chat_history, "")

    if history is None:
        history = []
    yield history, None# 立即回传一次，让UI先看到用户问题，输入框清空
    message = process_audio(audio, asr_project_id, asr_easyllm_id)
    if message is None:
        gr.Warning("未识别到有效的文字")
        return history

    history_openai_format = []
    if system_prompt and system_prompt.strip():
        history_openai_format.append({"role": "system", "content": system_prompt.strip()})
    total_history = len(history)
    if history_len < total_history:
        total_history = history_len

    for human, assistant in history[-total_history:]:
        history_openai_format.append({"role": "user", "content": human})
        if assistant is not None:
            history_openai_format.append({"role": "assistant", "content": assistant})
    history_openai_format.append({"role": "user", "content": message})

    payload = {
        "model": "Qwen2.5-72B-Instruct",
        "messages": history_openai_format,
        "stream": True
    }

    partial_message = ""

    new_history = history + [[message, ""]]
    yield new_history, None# 立即回传一次，让UI先看到用户问题，输入框清空
        
    with requests.post(url, headers=headers, data=json.dumps(payload), stream=True, timeout=300) as r:
        r.raise_for_status()
        r.encoding = 'utf-8'
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data: "):
                continue
            data_chunk = line[6:]
            if data_chunk == "[DONE]":
                break
            try:
                chunk = json.loads(data_chunk)
            except json.JSONDecodeError:
                continue

            choices = chunk.get("choices", [{}])
            if not choices:
                continue
            delta = choices[0].get("delta", {})
            if "content" in delta:
                partial_message += delta["content"]
                # print(delta["content"], end="", flush=True)
                # 实时更新最后一条助手消息
                new_history[-1][1] = partial_message
                yield new_history,None
        
def stream_tts(tts_project_id, tts_easyllm_id, history):
    if history is None:
        return
    tts_client = TTSClient(tts_project_id, tts_easyllm_id, stream=True)
    message = history[-1][1]
    audio_data = tts_client.stream_audio(message)
    for audio_frame in audio_data:
        yield audio_frame


with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("基于SophNet的语音对话")
    chatbot = gr.Chatbot(show_label=True,
                         show_copy_all_button=True,
                         render_markdown=True,
                         height=450)
    with gr.Row():
        history = gr.Slider(minimum=0,maximum=20,value=5,step=1,label="历史对话",interactive=True,scale=1)
        clear_button = gr.Button("清空对话",scale=1)
    clear_button.click(fn=lambda: [], inputs=[], outputs=[chatbot])

    try:
        asr_project_id = config["ASR"]["project_id"]
    except:
        asr_project_id = ""
    try:
        asr_easyllm_id = config["ASR"]["easyllm_id"]
    except:
        asr_easyllm_id = ""
    try:
        tts_project_id = config["TTS"]["project_id"]
    except:
        tts_project_id = ""
    try:
        tts_easyllm_id = config["TTS"]["easyllm_id"]
    except:
        tts_easyllm_id = ""

    with gr.Row():
        audio_input = gr.Audio(
            type="numpy",
            label="录音",
            sources=["microphone"],  # 只允许录音
            show_label=False
        )
        audio_output = gr.Audio(label="Result", streaming=True, autoplay=True, format="mp3", visible=True ,scale=0)
    

    system_prompt = gr.Textbox(label="System Prompt", placeholder="可选：系统提示词", lines=2)
    with gr.Accordion("参数设置", open=False):        
        with gr.Row():
            asr_project_id = gr.Textbox(label="ASR Project ID", value=asr_project_id, interactive=True, scale=1)
            asr_easyllm_id = gr.Textbox(label="ASR EasyLLM ID", value=asr_easyllm_id, interactive=True, scale=1)
        with gr.Row():
            tts_project_id = gr.Textbox(label="TTS Project ID", value=tts_project_id, interactive=True, scale=1)
            tts_easyllm_id = gr.Textbox(label="TTS EasyLLM ID", value=tts_easyllm_id, interactive=True, scale=1)


    evt=audio_input.stop_recording(
        fn=stream_llm,
        inputs=[audio_input, 
                asr_project_id, asr_easyllm_id, 
                chatbot, system_prompt, history],
        outputs=[chatbot,audio_input]
    )
    evt.then(
        fn=stream_tts,
        inputs=[tts_project_id, tts_easyllm_id, chatbot],
        outputs=[audio_output]
    )

demo.launch(server_name="0.0.0.0", server_port=7809)        