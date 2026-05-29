import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from backend.kg.builder import GraphBuilder
from backend.kg.neo4j_store import Neo4jGraphStore
from backend.kg.parsers import parse_case_file, read_text_file
from backend.kg.extractors import CaseSemanticExtractor


def check_case_exists(store, case_id):
    query = "MATCH (n:Case) WHERE n.id = $case_id RETURN n.id"
    result = store.run(query, {"case_id": case_id})
    return len(result) > 0


def process_single_case(store, file_path, extractor, kg_llm_enabled, verbose=True):
    try:
        parsed = parse_case_file(file_path)
        
        if check_case_exists(store, parsed.id):
            if verbose:
                print(f"   ⏭️  已存在，跳过")
            return {"status": "skipped", "reason": "已存在"}
        
        if verbose:
            print(f"   案例标题: {parsed.case_title}")
            print(f"   案号: {parsed.case_number}")
            print(f"   当事人: {parsed.party_names}")
            print(f"   处罚: {[p.raw_text for p in parsed.penalties]}")
            print(f"   引用法条: {[(c.law_title, c.article_label) for c in parsed.citations]}")
        
        if kg_llm_enabled:
            if verbose:
                print("   LLM提取语义信息...")
            raw_text = read_text_file(file_path)
            semantic = extractor.extract(parsed.case_title, raw_text, use_llm=True)
            if verbose and semantic.violation_concepts:
                print(f"   违法行为类型: {semantic.violation_concepts[:3]}")
        
        builder = GraphBuilder(store)
        builder._upsert_case(parsed)
        
        if verbose:
            print(f"   ✅ 成功")
        
        return {"status": "success", "citations": len(parsed.citations)}
    
    except Exception as e:
        if verbose:
            print(f"   ❌ 失败: {str(e)[:100]}")
        return {"status": "failed", "error": str(e)}


def test_single_case():
    store = Neo4jGraphStore()
    available, message = store.is_available()
    
    if not available:
        print(f"Neo4j: {message}")
        return
    
    print(f"Neo4j connected, KG_ENABLE_LLM={os.getenv('KG_ENABLE_LLM', 'true')}")
    
    cases_dir = Path(__file__).parent / "data" / "cases"
    txt_files = list(cases_dir.glob("*.txt"))
    
    if not txt_files:
        print("No .txt case files found")
        return
    
    test_file = txt_files[0]
    print(f"\n测试文件: {test_file.name}")
    print("=" * 60)
    
    kg_llm_enabled = os.getenv("KG_ENABLE_LLM", "true").lower() == "true"
    extractor = CaseSemanticExtractor()
    
    print("\n1. 解析案例文件...")
    parsed = parse_case_file(test_file)
    print(f"   案例标题: {parsed.case_title}")
    print(f"   案号: {parsed.case_number}")
    print(f"   当事人: {parsed.party_names}")
    print(f"   处罚: {[p.raw_text for p in parsed.penalties]}")
    print(f"   引用法条: {[(c.law_title, c.article_label) for c in parsed.citations]}")
    
    print("\n2. LLM提取语义信息...")
    raw_text = Path(parsed.file_path).read_text(encoding='utf-8', errors='ignore')
    semantic = extractor.extract(parsed.case_title, raw_text)
    print(f"\n   === LLM 提取结果 ===")
    print(f"   违法行为类型: {semantic.violation_concepts}")
    print(f"   摘要: {semantic.summary}")
    print(f"   ===================")
    
    print("\n3. 构建图谱节点和关系...")
    parsed.file_path = str(test_file)
    raw_text = read_text_file(test_file)
    semantic = extractor.extract(parsed.case_title, raw_text, use_llm=kg_llm_enabled)
    
    nodes, relationships = [], []
    
    case_node = {
        "label": "Case",
        "id": parsed.id,
        "properties": {
            "id": parsed.id,
            "case_title": parsed.case_title,
            "case_number": parsed.case_number,
            "authority": parsed.authority,
            "decision_date": parsed.decision_date,
            "fact_excerpt": parsed.fact_excerpt,
            "summary": semantic.summary or parsed.fact_excerpt,
        }
    }
    nodes.append(case_node)
    print(f"\n   [节点] Case: {parsed.case_title}")
    
    if parsed.authority:
        auth_id = f"authority:{parsed.authority}"
        nodes.append({"label": "Authority", "id": auth_id, "properties": {"name": parsed.authority}})
        relationships.append({"source_label": "Case", "source_id": parsed.id, "target_label": "Authority", "target_id": auth_id, "type": "DECIDED_BY"})
        print(f"   [节点] Authority: {parsed.authority}")
    
    for party_name in parsed.party_names:
        party_id = f"party:{party_name}"
        nodes.append({"label": "Party", "id": party_id, "properties": {"name": party_name}})
        relationships.append({"source_label": "Case", "source_id": parsed.id, "target_label": "Party", "target_id": party_id, "type": "INVOLVES_PARTY"})
        print(f"   [节点] Party: {party_name}")
    
    decision_id = f"penalty_decision:{parsed.id}"
    total_fine = sum(item.amount for item in parsed.penalties if item.kind == "罚款")
    nodes.append({"label": "PenaltyDecision", "id": decision_id, "properties": {"fine_amount": total_fine, "items": ", ".join([p.raw_text for p in parsed.penalties])}})
    relationships.append({"source_label": "Case", "source_id": parsed.id, "target_label": "PenaltyDecision", "target_id": decision_id, "type": "RESULTED_IN"})
    print(f"   [节点] PenaltyDecision: 罚款{total_fine}元")
    
    for citation in parsed.citations:
        relationships.append({"source_label": "Case", "source_id": parsed.id, "target_label": "LawArticle", "target_id": citation.article_id, "type": "CITES_ARTICLE", "properties": {"law_title": citation.law_title, "article_label": citation.article_label}})
        print(f"   [关系] CITES_ARTICLE -> {citation.article_id}")
    
    for concept in semantic.violation_concepts:
        concept_id = f"legal_concept:{concept}"
        nodes.append({"label": "LegalConcept", "id": concept_id, "properties": {"name": concept}})
        relationships.append({"source_label": "Case", "source_id": parsed.id, "target_label": "LegalConcept", "target_id": concept_id, "type": "INVOLVES_CONCEPT"})
        print(f"   [节点] LegalConcept: {concept}")
    
    print(f"\n   共 {len(nodes)} 个节点, {len(relationships)} 个关系")
    
    print("\n4. 写入Neo4j...")
    builder = GraphBuilder(store)
    builder._upsert_case(parsed)
    
    print("\n5. 验证图谱...")
    counts = store.get_counts()
    print(f"   Nodes: {counts.get('node_count', 0)}, Edges: {counts.get('edge_count', 0)}")
    
    print("\n6. 检查关联到法规图谱的情况...")
    if parsed.citations:
        for citation in parsed.citations[:3]:
            print(f"   正在查询: {citation.article_id}")
            print(f"   原始引用: {citation.law_title} - {citation.article_label}")
            
            query = "MATCH (n:LawArticle) WHERE n.id = $article_id RETURN n.id, n.article_label, n.law_title"
            result = store.run(query, {"article_id": citation.article_id})
            
            if result:
                print(f"   ✅ 找到法条: {result[0]}")
            else:
                print(f"   ❌ 未找到法条: {citation.article_id}")
                
                query_like = "MATCH (n:LawArticle) WHERE n.law_title CONTAINS $law_title RETURN n.id, n.article_label LIMIT 5"
                result_like = store.run(query_like, {"law_title": citation.law_title[:10]})
                if result_like:
                    print(f"   找到相似法条:")
                    for r in result_like:
                        print(f"      - {r['n.id']}")
                print(f"      提示: 请先构建法规图谱，或检查法条ID格式是否正确")
    else:
        print("   (无引用法条)")
    
    print("\n✅ 测试完成!")


def batch_process_cases():
    store = Neo4jGraphStore()
    available, message = store.is_available()
    
    if not available:
        print(f"Neo4j: {message}")
        return
    
    print(f"Neo4j connected, KG_ENABLE_LLM={os.getenv('KG_ENABLE_LLM', 'true')}")
    
    cases_dir = Path(__file__).parent / "data" / "cases"
    txt_files = sorted(cases_dir.glob("*.txt"))
    
    if not txt_files:
        print("No .txt case files found")
        return
    
    total_files = len(txt_files)
    print(f"\n开始批量处理 {total_files} 个案例文件...")
    print("=" * 60)
    
    kg_llm_enabled = os.getenv("KG_ENABLE_LLM", "true").lower() == "true"
    extractor = CaseSemanticExtractor()
    
    stats = {"success": 0, "failed": 0, "skipped": 0, "total_citations": 0}
    
    for idx, file_path in enumerate(txt_files, 1):
        print(f"\n[{idx:3d}/{total_files}] {file_path.name}")
        
        result = process_single_case(store, file_path, extractor, kg_llm_enabled, verbose=False)
        
        if result["status"] == "success":
            stats["success"] += 1
            stats["total_citations"] += result.get("citations", 0)
            print(f"   ✅ 成功")
        elif result["status"] == "skipped":
            stats["skipped"] += 1
            print(f"   ⏭️  已存在，跳过")
        else:
            stats["failed"] += 1
            print(f"   ❌ 失败: {result.get('error', 'Unknown error')[:50]}")
        
        if idx % 10 == 0:
            print(f"\n进度: {idx}/{total_files} ({idx/total_files*100:.1f}%)")
            print(f"  成功: {stats['success']}, 跳过: {stats['skipped']}, 失败: {stats['failed']}")
    
    print("\n" + "=" * 60)
    print("批量处理完成!")
    print(f"总文件数: {total_files}")
    print(f"成功: {stats['success']}")
    print(f"跳过(已存在): {stats['skipped']}")
    print(f"失败: {stats['failed']}")
    print(f"总引用法条数: {stats['total_citations']}")
    
    counts = store.get_counts()
    print(f"\n图谱统计:")
    print(f"  节点数: {counts.get('node_count', 0)}")
    print(f"  关系数: {counts.get('edge_count', 0)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构建案例图谱")
    parser.add_argument("--batch", action="store_true", help="批量处理所有案例")
    args = parser.parse_args()
    
    if args.batch:
        batch_process_cases()
    else:
        test_single_case()