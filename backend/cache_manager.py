"""
缓存管理器 - 使用Redis缓存检索结果
"""
import redis
import json
import hashlib
import time
from typing import Dict, Any, Optional


class CacheManager:
    """缓存管理器"""

    def __init__(self, host='localhost', port=6379, db=0):
        """初始化缓存管理器"""
        try:
            self.redis_client = redis.Redis(
                host=host,
                port=port,
                db=db,
                decode_responses=True
            )
            self.redis_client.ping()
            self.enabled = True
            print("[OK] Redis缓存已启用")
        except Exception as e:
            print(f"[WARN] Redis连接失败，使用内存缓存: {e}")
            self.redis_client = None
            self.enabled = False
            self.memory_cache = {}

    def _generate_key(self, query: str, top_k: int = 5) -> str:
        """生成缓存键"""
        hash_str = f"{query}:{top_k}"
        return f"retrieve:{hashlib.md5(hash_str.encode()).hexdigest()}"

    def _clean_data(self, data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """清理数据中的None值，确保可以序列化"""
        if data is None:
            return None
        if isinstance(data, dict):
            cleaned = {}
            for key, value in data.items():
                if value is None:
                    continue
                cleaned_value = self._clean_data(value)
                if cleaned_value is not None:
                    cleaned[key] = cleaned_value
            return cleaned if cleaned else None
        elif isinstance(data, list):
            cleaned = []
            for item in data:
                if item is None:
                    continue
                cleaned_item = self._clean_data(item)
                if cleaned_item is not None:
                    cleaned.append(cleaned_item)
            return cleaned if cleaned else None
        else:
            return data

    def get(self, query: str, top_k: int = 5) -> Optional[Dict[str, Any]]:
        """获取缓存"""
        key = self._generate_key(query, top_k)

        if self.enabled and self.redis_client:
            try:
                cached = self.redis_client.get(key)
                if cached:
                    return json.loads(cached)
            except Exception as e:
                print(f"⚠️ Redis获取失败: {e}")
        else:
            if key in self.memory_cache:
                cached_data = self.memory_cache[key]
                if isinstance(cached_data, dict) and "data" in cached_data:
                    return cached_data["data"]
                return cached_data

        return None

    def set(self, query: str, top_k: int, data: Dict[str, Any], expire: int = 3600) -> bool:
        """设置缓存"""
        if data is None:
            return False

        key = self._generate_key(query, top_k)

        try:
            cleaned_data = self._clean_data(data)

            if cleaned_data is None:
                return False

            serialized = json.dumps(cleaned_data, ensure_ascii=False)
            if serialized is None:
                return False

            if self.enabled and self.redis_client:
                try:
                    self.redis_client.setex(key, expire, serialized)
                except (TypeError, ValueError) as e:
                    print(f"⚠️ JSON序列化失败，跳过缓存: {e}")
                    return False
            else:
                self.memory_cache[key] = {
                    "data": cleaned_data,
                    "expire_at": time.time() + expire
                }
            return True
        except Exception as e:
            print(f"⚠️ 缓存设置失败: {e}")
            return False

    def delete(self, query: str, top_k: int = 5) -> bool:
        """删除缓存"""
        key = self._generate_key(query, top_k)

        try:
            if self.enabled and self.redis_client:
                self.redis_client.delete(key)
            else:
                if key in self.memory_cache:
                    del self.memory_cache[key]
            return True
        except Exception as e:
            print(f"⚠️ 缓存删除失败: {e}")
            return False

    def clear_expired(self):
        """清理过期的内存缓存"""
        if not self.enabled:
            current_time = time.time()
            expired_keys = [
                key for key, value in self.memory_cache.items()
                if value.get("expire_at", 0) < current_time
            ]
            for key in expired_keys:
                del self.memory_cache[key]

    def clear_all(self):
        """清理所有缓存"""
        try:
            if self.enabled and self.redis_client:
                keys = self.redis_client.keys("retrieve:*")
                if keys:
                    self.redis_client.delete(*keys)
            else:
                self.memory_cache.clear()
            return True
        except Exception as e:
            print(f"⚠️ 缓存清理失败: {e}")
            return False


cache_manager = CacheManager()
