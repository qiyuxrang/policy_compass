"""开发模式一键启动：读取 .env 后起服务（Milvus 需先 docker compose up -d milvus）。"""

import uvicorn
from dotenv import load_dotenv

if __name__ == "__main__":
    from policy_compass.config import ensure_direct_llm

    load_dotenv()
    ensure_direct_llm()
    uvicorn.run("policy_compass.app.main:app", host="0.0.0.0", port=8080, reload=True)
