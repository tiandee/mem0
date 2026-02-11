"""
Mem0 基础功能测试脚本
使用 infer=False 模式跳过 LLM 调用 + HuggingFace 本地 Embedding
完全离线测试向量库的 CRUD 和用户隔离功能
"""
import os
import json

# 设置假的 API Key（防止 openai 库初始化报错）
os.environ["OPENAI_API_KEY"] = "sk-fake-key-for-testing"

from mem0 import Memory
from mem0.configs.base import MemoryConfig

def print_section(title):
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")

def print_result(label, data):
    print(f"\n📌 {label}:")
    print(json.dumps(data, indent=2, ensure_ascii=False))

def main():
    # ========================================
    # 初始化 Memory（使用 HuggingFace 本地 Embedding）
    # ========================================
    print_section("1. 初始化 Memory")
    
    config = MemoryConfig(
        embedder={
            "provider": "huggingface",
            "config": {
                "model": "sentence-transformers/all-MiniLM-L6-v2",
                "embedding_dims": 384,
            },
        },
        vector_store={
            "provider": "qdrant",
            "config": {
                "collection_name": "mem0_test",
                "embedding_model_dims": 384,
                "path": os.path.expanduser("~/.mem0/qdrant_data"),
                "on_disk": True,
            },
        },
    )
    memory = Memory(config=config)
    print("✅ Memory 初始化成功")
    print("   - Embedding: HuggingFace all-MiniLM-L6-v2 (本地)")
    print("   - VectorStore: Qdrant (持久化到 ~/.mem0/qdrant_data/)")

    # 清空旧数据，确保每次测试干净起步
    memory.reset()
    print("🧹 已清空旧数据")

    # ========================================
    # Case 1: 添加记忆 - Alice
    # ========================================
    print_section("2. 添加记忆 (add) - 为 Alice 添加")
    
    result_alice_1 = memory.add(
        [{"role": "user", "content": "我喜欢吃川菜，特别是麻辣火锅"}],
        user_id="alice",
        infer=False,
    )
    print_result("Alice 记忆 1", result_alice_1)

    result_alice_2 = memory.add(
        [{"role": "user", "content": "我住在北京朝阳区"}],
        user_id="alice",
        infer=False,
    )
    print_result("Alice 记忆 2", result_alice_2)

    result_alice_3 = memory.add(
        [{"role": "user", "content": "我是一名软件工程师，主要写 Python 和 Java"}],
        user_id="alice",
        infer=False,
    )
    print_result("Alice 记忆 3", result_alice_3)

    # ========================================
    # Case 2: 添加记忆 - Bob
    # ========================================
    print_section("3. 添加记忆 (add) - 为 Bob 添加")
    
    result_bob_1 = memory.add(
        [{"role": "user", "content": "我是素食主义者，不吃肉"}],
        user_id="bob",
        infer=False,
    )
    print_result("Bob 记忆 1", result_bob_1)

    result_bob_2 = memory.add(
        [{"role": "user", "content": "我住在上海浦东"}],
        user_id="bob",
        infer=False,
    )
    print_result("Bob 记忆 2", result_bob_2)

    # ========================================
    # Case 3: 获取所有记忆 - 验证用户隔离
    # ========================================
    print_section("4. 获取所有记忆 (get_all) - 用户隔离验证")
    
    alice_memories = memory.get_all(user_id="alice")
    print_result(f"Alice 的所有记忆 (期望 3 条)", alice_memories)
    assert len(alice_memories["results"]) == 3, f"❌ Alice 应有 3 条记忆, 实际 {len(alice_memories['results'])}"
    print("✅ Alice 记忆数量正确: 3 条")

    bob_memories = memory.get_all(user_id="bob")
    print_result(f"Bob 的所有记忆 (期望 2 条)", bob_memories)
    assert len(bob_memories["results"]) == 2, f"❌ Bob 应有 2 条记忆, 实际 {len(bob_memories['results'])}"
    print("✅ Bob 记忆数量正确: 2 条")

    # ========================================
    # Case 4: 语义搜索 + 用户隔离
    # ========================================
    print_section("5. 搜索记忆 (search) - 语义搜索 + 用户隔离")
    
    alice_search = memory.search("饮食偏好", user_id="alice", limit=3)
    print_result("搜索 Alice '饮食偏好' (期望返回川菜相关)", alice_search)
    
    bob_search = memory.search("饮食偏好", user_id="bob", limit=3)
    print_result("搜索 Bob '饮食偏好' (期望返回素食相关)", bob_search)

    # 验证搜索结果的用户隔离性
    for r in alice_search["results"]:
        assert r.get("user_id") == "alice", f"❌ Alice 搜索结果中出现非 alice 的数据: {r}"
    print("✅ Alice 搜索结果只包含 Alice 的记忆")
    
    for r in bob_search["results"]:
        assert r.get("user_id") == "bob", f"❌ Bob 搜索结果中出现非 bob 的数据: {r}"
    print("✅ Bob 搜索结果只包含 Bob 的记忆")

    # ========================================
    # Case 5: 获取单条记忆 (get)
    # ========================================
    print_section("6. 获取单条记忆 (get)")
    
    memory_id = result_alice_1["results"][0]["id"]
    single_memory = memory.get(memory_id)
    print_result(f"获取 Alice 记忆 (ID: {memory_id[:8]}...)", single_memory)

    # ========================================
    # Case 6: 更新记忆 10 次 (update)
    # ========================================
    print_section("7. 更新记忆 10 次 (update)")
    
    foods = ["湘菜", "粤菜", "鲁菜", "浙菜", "闽菜", "苏菜", "徽菜", "日料", "韩餐", "意大利菜"]
    for i, food in enumerate(foods):
        memory.update(memory_id, data=f"我喜欢吃{food}")
        print(f"  第 {i+1} 次更新 → {food}")
    
    updated_memory = memory.get(memory_id)
    print_result("第 10 次更新后的记忆", updated_memory)
    assert "意大利菜" in updated_memory["memory"], "❌ 最终更新失败"
    print("✅ 10 次更新均成功")

    # ========================================
    # Case 7: 查看记忆历史 (history) - 验证 1 ADD + 10 UPDATE = 11 条
    # ========================================
    print_section("8. 查看记忆历史 (history) - 期望 11 条")
    
    history = memory.history(memory_id)
    print_result(f"记忆历史 (共 {len(history)} 条)", history)
    assert len(history) == 11, f"❌ 历史应有 11 条 (1 ADD + 10 UPDATE), 实际 {len(history)}"
    
    # 验证第一条是 ADD，后面 10 条是 UPDATE
    assert history[0]["event"] == "ADD", "❌ 第一条应为 ADD"
    for i in range(1, 11):
        assert history[i]["event"] == "UPDATE", f"❌ 第 {i+1} 条应为 UPDATE"
    print("✅ 历史记录正确: 1 ADD + 10 UPDATE = 11 条")

    # ========================================
    # Case 8: 删除单条记忆 (delete)
    # ========================================
    print_section("9. 删除记忆 (delete)")
    
    memory.delete(memory_id)
    alice_after_delete = memory.get_all(user_id="alice")
    print_result(f"删除后 Alice 的记忆 (期望 2 条)", alice_after_delete)
    assert len(alice_after_delete["results"]) == 2, f"❌ 删除后 Alice 应有 2 条, 实际 {len(alice_after_delete['results'])}"
    print("✅ 删除成功，Alice 剩余 2 条记忆")

    # ========================================
    # Case 9: 重置所有记忆 (reset) — 注释掉以验证持久化
    # ========================================
    print_section("10. 重置所有记忆 (reset) - 已跳过，保留数据验证持久化")
    # memory.reset()
    print("⏭️ 跳过 reset，数据保留在 ~/.mem0/qdrant_data/")

    # ========================================
    # 总结
    # ========================================
    print_section("🎉 所有基础测试通过！")
    print("""
测试覆盖:
  ✅ add     - 添加记忆
  ✅ get     - 获取单条记忆
  ✅ get_all - 获取用户所有记忆
  ✅ search  - 语义搜索 (本地 HuggingFace Embedding)
  ✅ update  - 更新记忆
  ✅ history - 记忆变更历史
  ✅ delete  - 删除记忆
  ✅ reset   - 重置所有记忆
  ✅ 用户隔离 - Alice/Bob 数据完全隔离
""")

if __name__ == "__main__":
    main()
