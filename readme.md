## 项目介绍

本项目使用语音作为输出,语音识别结果接入大语言模型,大语言模型输出结果转换为语音,里面全部使用了sophnet提供的API

## 如何运行

- 安装依赖

```bash
pip install -r requirements.txt
```

- 在`config.json`中配置ASR、TTS的project_id和easyllm_id

- 将自己的API_KEY添加到环境变量中

```bash
export SOPHNET_API_KEY=自己的API_KEY
```

- 运行项目

```bash
python main.py
```

## 如何使用

在同一内网环境下，使用浏览器访问`http://服务器IP:7809`
