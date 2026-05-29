"""文档向量化并写入 Milvus - 支持密集+稀疏向量"""
import json
from .embedding import EmbeddingService
from .milvus_client import MilvusManager


class MilvusWriter:
    """文档向量化并写入 Milvus 服务 - 支持混合检索"""

    def __init__(self, embedding_service: EmbeddingService = None, milvus_manager: MilvusManager = None):
        self.embedding_service = embedding_service or EmbeddingService()
        self.milvus_manager = milvus_manager or MilvusManager()

    def write_documents(self, documents: list[dict], batch_size: int = 50):
        """
        批量写入文档到 Milvus（同时生成密集和稀疏向量）
        :param documents: 文档列表
        :param batch_size: 批次大小
        """
        if not documents:
            return

        self.milvus_manager.init_collection()
        
        # 先拟合语料库（用于 BM25 IDF 计算）
        all_texts = [doc["text"] for doc in documents]
        self.embedding_service.fit_corpus(all_texts)

        total = len(documents)
        for i in range(0, total, batch_size):
            batch = documents[i:i + batch_size]
            texts = [doc["text"] for doc in batch]
            
            # 同时生成密集向量和稀疏向量
            dense_embeddings, sparse_embeddings = self.embedding_service.get_all_embeddings(texts)

            insert_data = [
                {
                    "dense_embedding": dense_emb,
                    "sparse_embedding": sparse_emb,
                    "user_id": doc.get("user_id", ""),
                    "text": doc["text"],
                    "filename": doc["filename"],
                    "file_type": doc["file_type"],
                    "file_path": doc.get("file_path", ""),
                    "page_number": doc.get("page_number", 0),
                    "chunk_idx": doc.get("chunk_idx", 0),
                    "chunk_id": doc.get("chunk_id", ""),
                    "parent_chunk_id": doc.get("parent_chunk_id", ""),
                    "root_chunk_id": doc.get("root_chunk_id", ""),
                    "chunk_level": doc.get("chunk_level", 0),
                }
                for doc, dense_emb, sparse_emb in zip(batch, dense_embeddings, sparse_embeddings)
            ]

            self.milvus_manager.insert(insert_data)
    
    def write(self, chunks: list[dict], filename: str = ""):
        """
        写入文档块到 Milvus
        :param chunks: 文档块列表
        :param filename: 文件名
        """
        documents = []
        for i, chunk in enumerate(chunks):
            doc = {
                "text": chunk.get("text", ""),
                "filename": filename,
                "file_type": chunk.get("file_type", ""),
                "file_path": chunk.get("file_path", ""),
                "page_number": chunk.get("page_number", 0),
                "chunk_idx": i,
                "chunk_id": chunk.get("chunk_id", ""),
                "parent_chunk_id": chunk.get("parent_chunk_id", ""),
                "root_chunk_id": chunk.get("root_chunk_id", ""),
                "chunk_level": chunk.get("chunk_level", 0),
                "user_id": chunk.get("user_id", ""),
            }
            documents.append(doc)
        
        self.write_documents(documents)
    
    def delete_by_filename(self, filename: str, user_id: str = ""):
        """
        根据文件名删除文档
        :param filename: 文件名
        :param user_id: 用户ID（可选）
        """
        if user_id:
            filter_expr = f'filename == "{filename}" && user_id == "{user_id}"'
        else:
            filter_expr = f'filename == "{filename}"'
        
        self.milvus_manager.delete(filter_expr)
