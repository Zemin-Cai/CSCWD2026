# -*- coding: utf-8 -*-
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Tuple
from nltk.stem import SnowballStemmer
from wordcloud import WordCloud
import networkx as nx
from scipy.stats import chi2_contingency

# 设置中文字体和样式
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300

STEMMER = SnowballStemmer("english")

# from NLTK
STOPWORDS = {
    'a', 'about', 'above', 'after', 'again', 'against', 'ain', 'all', 'am', 'an', 'and', 'any', 'are', 'aren', "aren't", 'as', 'at', 'be', 'because', 'been', 
    'before', 'being', 'below', 'between', 'both', 'but', 'by', 'can', 'couldn', "couldn't", 'd', 'did', 'didn', "didn't", 'do', 'does', 'doesn', "doesn't", 
    'doing', 'don', "don't", 'down', 'during', 'each', 'few', 'for', 'from', 'further', 'had', 'hadn', "hadn't", 'has', 'hasn', "hasn't", 'have', 'haven', 
    "haven't", 'having', 'he', "he'd", "he'll", 'her', 'here', 'hers', 'herself', "he's", 'him', 'himself', 'his', 'how', 'i', "i'd", 'if', "i'll", "i'm", 
    'in', 'into', 'is', 'isn', "isn't", 'it', "it'd", "it'll", "it's", 'its', 'itself', "i've", 'just', 'll', 'm', 'ma', 'me', 'mightn', "mightn't", 'more', 
    'most', 'mustn', "mustn't", 'my', 'myself', 'needn', "needn't", 'no', 'nor', 'not', 'now', 'o', 'of', 'off', 'on', 'once', 'only', 'or', 'other', 'our', 
    'ours', 'ourselves', 'out', 'over', 'own', 're', 's', 'same', 'shan', "shan't", 'she', "she'd", "she'll", "she's", 'should', 'shouldn', "shouldn't", 
    "should've", 'so', 'some', 'such', 't', 'than', 'that', "that'll", 'the', 'their', 'theirs', 'them', 'themselves', 'then', 'there', 'these', 'they', 
    "they'd", "they'll", "they're", "they've", 'this', 'those', 'through', 'to', 'too', 'under', 'until', 'up', 've', 'very', 'was', 'wasn', "wasn't", 'we', 
    "we'd", "we'll", "we're", 'were', 'weren', "weren't", "we've", 'what', 'when', 'where', 'which', 'while', 'who', 'whom', 'why', 'will', 'with', 'won', 
    "won't", 'wouldn', "wouldn't", 'y', 'you', "you'd", "you'll", 'your', "you're", 'yours', 'yourself', 'yourselves', "you've", "ought", "among", "via", "towards",
     "within", 

    # domain-specific list
    'method', 'approach', 'framework', 'study', 'analysis', 'application', 'applications',
    'case', 'cases', 'data', 'user', 'users', 'task', 'tasks', 'work', 'research', 'paper', 'novel', 'new',
    'improved', 'enhanced', 'efficient', 'effective', 'performance', 'evaluation', 'experimental', 'results',
    "based", "using",'proposed', 'efficiently'
}

def ensure_output_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)

def load_and_preprocess_data(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    
    # 过滤2015-2025年数据
    df = df[(df['year'] >= 2015) & (df['year'] <= 2025)].copy()
    
    # 去除空标题
    df = df.dropna(subset=['title']).copy()
    
    # 去重
    before = len(df)
    df = df.drop_duplicates(subset=['title'])
    after = len(df)
    if before != after:
        print(f"去除重复标题: {before-after} 条")
    
    print(f"数据加载完成: {len(df)} 篇论文 ({df['year'].min()}-{df['year'].max()})")
    return df

def normalize_text(text: str) -> str:
    text = str(text).lower()
    
    # 保留字母、数字、空格、连字符、下划线
    text = re.sub(r'[^a-z0-9\s\-_]', ' ', text)
    
    # 合并多个空格
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def extract_keywords(text: str) -> List[str]:
    words = text.split()
    
    # 过滤停用词和短词
    filtered = [w for w in words if w not in STOPWORDS and len(w) > 2]
    
    # 茎化处理
    stemmed = [STEMMER.stem(w) for w in filtered]
    
    return stemmed

def compute_keyword_frequencies(df: pd.DataFrame) -> Counter:
    all_keywords: List[str] = []
    for title in df['title_norm']:
        keywords = extract_keywords(title)
        all_keywords.extend(keywords)
    return Counter(all_keywords)

def get_top_keywords(keyword_freq: Counter, n: int = 20) -> List[str]:
    return [word for word, _ in keyword_freq.most_common(n)]

def compute_yearly_keyword_trends(df: pd.DataFrame, keywords: List[str]) -> pd.DataFrame:
    years = sorted(df['year'].unique())
    trend_data: List[Dict[str, float]] = []
    for year in years:
        year_df = df[df['year'] == year]
        year_total = len(year_df)
        year_counts: Dict[str, float] = {}
        for stem in keywords:
            count = 0
            for title in year_df['title_norm']:
                toks = extract_keywords(title)
                count += sum(1 for t in set(toks) if t == stem)
            year_counts[stem] = (count / year_total) * 100 if year_total > 0 else 0.0
        year_counts['year'] = year
        trend_data.append(year_counts)
    return pd.DataFrame(trend_data).set_index('year')

def build_cooccurrence_matrix(df: pd.DataFrame, keywords: List[str], display_map: Dict[str, str]) -> Dict[Tuple[str, str], int]:
    cooccurrence = defaultdict(int)
    keyword_set = set(keywords)
    
    for title in df['title_norm']:
        stems = [kw for kw in extract_keywords(title) if kw in keyword_set]
        # map to human-readable labels
        title_keywords = [display_map.get(s, s) for s in stems]
        title_keywords = list(set(title_keywords))  # 去重（按展示标签）
        
        # 计算两两共现
        for i in range(len(title_keywords)):
            for j in range(i + 1, len(title_keywords)):
                pair = tuple(sorted([title_keywords[i], title_keywords[j]]))
                cooccurrence[pair] += 1
    
    return dict(cooccurrence)

def split_periods(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    early_df = df[df['year'] <= 2019].copy()
    recent_df = df[df['year'] >= 2020].copy()
    return early_df, recent_df

def plot_annual_counts(df: pd.DataFrame, output_dir: Path) -> None:
    yearly_counts = df['year'].value_counts().sort_index()
    
    plt.figure(figsize=(14, 7))

    colors = ['#006BA6' if year != 2020 else '#FF4C4C' for year in yearly_counts.index]

    bars = plt.bar(yearly_counts.index, yearly_counts.values, 
                   color=colors, edgecolor='white', linewidth=1.5, alpha=0.85)

    plt.plot(yearly_counts.index, yearly_counts.values, 
             color='#2D2D2D', linestyle='-', marker='o', markersize=8,
             linewidth=3, alpha=0.7, zorder=5)

    years = list(yearly_counts.index)
    plt.xticks(years, [str(y) for y in years], fontsize=18, fontweight='bold', color='#333333', rotation=0)

    plt.xlabel('Year', fontsize=24, fontweight='bold', color='#333333')
    plt.ylabel('Number of Papers', fontsize=24, fontweight='bold', color='#333333')

    plt.yticks(fontsize=24, fontweight='bold', color='#333333')

    plt.grid(True, alpha=0.3, axis='y', linestyle='--', color='grey', zorder=0)

    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 10, round(yval, 0), 
                 ha='center', fontsize=16, color='#333333', fontweight='bold')

    plt.tight_layout()

    plt.savefig(output_dir / 'fig1_annual_counts.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("图1: 年度论文数量柱状图 已保存")

def plot_wordcloud(keyword_freq: Counter, output_dir: Path, display_map: Dict[str, str]) -> None:
    
    label_freq: Dict[str, int] = defaultdict(int)
    for stem, cnt in keyword_freq.items():
        label = display_map.get(stem, stem)
        label_freq[label] += int(cnt)
    # 过滤低频词
    filtered_freq = {k: v for k, v in label_freq.items() if v >= 3}
    
    wordcloud = WordCloud(
        width=1200, height=600,
        background_color='white',
        max_words=100,
        colormap='viridis',
        relative_scaling=0.5,
        contour_width=1,
        random_state=42
    ).generate_from_frequencies(filtered_freq)
    
    plt.figure(figsize=(15, 8))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.tight_layout(pad=0)
    
    plt.savefig(output_dir / 'fig2_wordcloud.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("图2: 整体关键词词云图 已保存")

def plot_cooccurrence_network(cooccurrence: Dict[Tuple[str, str], int], 
                             top_keywords: List[str], output_dir: Path) -> None:
    
    # 过滤低频共现
    min_cooccur = 3
    filtered_pairs = {pair: count for pair, count in cooccurrence.items() 
                     if count >= min_cooccur}
    
    if not filtered_pairs:
        print("没有足够的共现关系，跳过网络图生成")
        return
    
    G = nx.Graph()
    
    # 添加边
    for (word1, word2), weight in filtered_pairs.items():
        G.add_edge(word1, word2, weight=weight)
    
    degree_centrality = nx.degree_centrality(G)
    betweenness_centrality = nx.betweenness_centrality(G)

    node_sizes = [300 + 3000 * degree_centrality.get(node, 0) for node in G.nodes()]

    node_colors = [betweenness_centrality.get(node, 0) for node in G.nodes()]

    edge_widths = [G[u][v]['weight'] * 0.5 for u, v in G.edges()]
    
    plt.figure(figsize=(16, 9))
    
    pos = nx.spring_layout(G, k=2, iterations=50, seed=42)

    nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color=node_colors,
                          cmap='viridis', alpha=0.8)
    nx.draw_networkx_edges(G, pos, width=edge_widths, alpha=0.6, edge_color='gray')
    nx.draw_networkx_labels(G, pos, font_size=14, font_weight='bold')
    
    plt.axis('off')
    #plt.tight_layout()
    plt.subplots_adjust(
    left=0.1,   
    right=0.8, 
    top=0.8,   
    bottom=0.1  
    )
    
    plt.savefig(output_dir / 'fig3_cooccurrence_network.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("图3: 关键词共现网络图 已保存")


def plot_heatmap(trend_df: pd.DataFrame, output_dir: Path, display_map: Dict[str, str]) -> None:
    heatmap_data = trend_df.T

    readable_index = [display_map.get(stem, stem) for stem in heatmap_data.index]
    heatmap_data.index = readable_index
    
    plt.figure(figsize=(12, 8))
    
    ax = sns.heatmap(heatmap_data, 
                annot=True, 
                fmt='.1f',
                cmap='YlOrRd',
                cbar_kws={'label': 'Percentage (%)'},
                annot_kws={"size": 12} ,
                linewidths=0.5)
    cbar = ax.collections[0].colorbar
    cbar.ax.set_ylabel('Percentage (%)', fontsize=14, rotation=90, labelpad=15)
    cbar.ax.tick_params(labelsize=12)

    plt.xlabel('Year', fontsize=24, fontweight='bold')
    plt.ylabel('Keywords', fontsize=24, fontweight='bold')
    plt.xticks(rotation=45, fontsize=16, fontweight='bold')
    plt.yticks(rotation=0, fontsize=16, fontweight='bold')
    plt.tight_layout()
    
    plt.savefig(output_dir / 'fig5_heatmap.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("图5: 主题演进热力图 已保存")


def plot_keyword_small_multiples(trend_df: pd.DataFrame, output_dir: Path, display_map: Dict[str, str]) -> None:
    cols = list(trend_df.columns)
    n = len(cols)
    ncols = 5
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2*ncols, 2.8*nrows), sharex=True)
    axes = np.array(axes).reshape(nrows, ncols)
    years = trend_df.index.values
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#17becf', '#bcbd22']
    for idx, stem in enumerate(cols):
        r = idx // ncols
        c = idx % ncols
        ax = axes[r, c]
        series = trend_df[stem].values
        ax.plot(years, series, color=colors[idx % len(colors)], linewidth=2.2)
        ax.fill_between(years, 0, series, color=colors[idx % len(colors)], alpha=0.12)
        ax.axvspan(2019.5, 2020.5, alpha=0.08, color='red')

        label = display_map.get(stem, stem)
        ax.text(0.02, 0.98, label,
                transform=ax.transAxes, va='top', ha='left',
                fontsize=13, fontweight='bold', color='#222222',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='#dddddd', alpha=0.9))
        ax.grid(True, axis='y', alpha=0.2)
        ax.set_ylim(bottom=0)
        # 增大刻度字体
        ax.tick_params(axis='both', which='major', labelsize=11)
        if r == nrows - 1:
            ax.set_xlabel('Year', fontsize=12, fontweight='bold')
        if c == 0:
            ax.set_ylabel('%', fontsize=12, fontweight='bold')
    for k in range(n, nrows*ncols):
        r = k // ncols
        c = k % ncols
        axes[r, c].axis('off')
    plt.tight_layout()
    plt.savefig(output_dir / 'fig4b_keyword_small_multiples.png', dpi=300, bbox_inches='tight')
    plt.close()
    print("图4B：关键词小面板图 已保存")

def create_table1_top_keywords(keyword_freq: Counter, output_dir: Path, display_map: Dict[str, str]) -> None:
    top_20 = keyword_freq.most_common(20)
    total_count = sum(keyword_freq.values())
    table_data: List[Dict[str, str]] = []
    for i, (stem, count) in enumerate(top_20, 1):
        percentage = (count / total_count) * 100 if total_count else 0
        label = display_map.get(stem, stem)
        table_data.append({'Rank': i, 'Keyword': label, 'Frequency': count, 'Percentage': f"{percentage:.2f}%"})
    pd.DataFrame(table_data).to_csv(output_dir / 'table1_top_keywords.csv', index=False, encoding='utf-8')
    print("表1: Top 20 高频关键词总览 已保存")

def create_table2_period_comparison(early_df: pd.DataFrame, recent_df: pd.DataFrame, output_dir: Path, display_map: Dict[str, str]) -> None:
    early_freq = compute_keyword_frequencies(early_df)
    recent_freq = compute_keyword_frequencies(recent_df)
    early_top = early_freq.most_common(15)
    recent_top = recent_freq.most_common(15)
    max_len = max(len(early_top), len(recent_top))
    rows: List[Dict[str, str]] = []
    for i in range(max_len):
        row: Dict[str, str] = {}
        if i < len(early_top):
            e_stem, e_cnt = early_top[i]
            row['Early_Rank'] = i + 1
            row['Early_Keyword'] = display_map.get(e_stem, e_stem)
            #row['Early_Stem'] = e_stem
            row['Early_Frequency'] = e_cnt
        else:
            row['Early_Rank'] = ''
            row['Early_Keyword'] = ''
            #row['Early_Stem'] = ''
            row['Early_Frequency'] = ''
        if i < len(recent_top):
            r_stem, r_cnt = recent_top[i]
            row['Recent_Rank'] = i + 1
            row['Recent_Keyword'] = display_map.get(r_stem, r_stem)
            #row['Recent_Stem'] = r_stem
            row['Recent_Frequency'] = r_cnt
        else:
            row['Recent_Rank'] = ''
            row['Recent_Keyword'] = ''
            #row['Recent_Stem'] = ''
            row['Recent_Frequency'] = ''
        rows.append(row)
    pd.DataFrame(rows).to_csv(output_dir / 'table2_period_comparison.csv', index=False, encoding='utf-8')
    print("表2: 早期 vs. 近期主题对比表 已保存")


def create_table3_growth_analysis(early_df: pd.DataFrame, recent_df: pd.DataFrame, output_dir: Path, display_map: Dict[str, str]) -> None:
    early_freq = compute_keyword_frequencies(early_df)
    recent_freq = compute_keyword_frequencies(recent_df)
    MIN_EARLY_COUNT = 5
    candidate_stems = {stem for stem, count in early_freq.items() if count >= MIN_EARLY_COUNT}

    early_total = len(early_df)
    recent_total = len(recent_df)

    rows: List[Dict[str, str]] = []
    for stem in candidate_stems:
        e_cnt = early_freq.get(stem, 0)
        r_cnt = recent_freq.get(stem, 0)
        e_prop = (e_cnt / early_total) * 100 if early_total > 0 else 0.0
        r_prop = (r_cnt / recent_total) * 100 if recent_total > 0 else 0.0
        growth = ((r_prop - e_prop) / e_prop) * 100 if e_prop > 0 else 0.0

        # 显著性：2x2列联表卡方检验
        p_value = None
        
        table = [[e_cnt, max(early_total - e_cnt, 0)], [r_cnt, max(recent_total - r_cnt, 0)]]
        chi2, p, dof, exp = chi2_contingency(table, correction=False)
        p_value = float(p)


        # 显著性星标
        if p_value is None:
            sig = 'NA'
        elif p_value < 0.001:
            sig = '***'
        elif p_value < 0.01:
            sig = '**'
        elif p_value < 0.05:
            sig = '*'
        else:
            sig = 'ns'

        label = display_map.get(stem, stem)
        rows.append({
            'Keyword': label,
            'Stem': stem,
            'Early_Count': e_cnt,
            'Recent_Count': r_cnt,
            'Early_Avg_%': f"{e_prop:.2f}",
            'Recent_Avg_%': f"{r_prop:.2f}",
            'Growth_%': f"{growth:.1f}",
            'p_value': f"{p_value:.3g}" if p_value is not None else 'NA',
            'Signif': sig
        })

    rows.sort(key=lambda x: float(x['Growth_%']) if x['Growth_%'] not in ('', 'NA') else -1, reverse=True)
    df = pd.DataFrame(rows)
    df.head(10).to_csv(output_dir / 'table3_growth_with_significance.csv', index=False, encoding='utf-8')
    print("表3: 增长率与显著性检验表 已保存")

def build_stem_display_map(df: pd.DataFrame) -> Dict[str, str]:
    stem_to_counts: Dict[str, Counter] = defaultdict(Counter)
    for text in df['title_norm']:
        words = text.split()
        # 过滤停用词与短词，仅用于展示统计，不茎化
        filtered = [w for w in words if w not in STOPWORDS and len(w) > 2]
        for w in filtered:
            s = STEMMER.stem(w)
            stem_to_counts[s][w] += 1
    display_map: Dict[str, str] = {}
    for s, cnt in stem_to_counts.items():
        # 选择频次最高的原词；若并列，选择长度更长的以更自然
        best = sorted(cnt.items(), key=lambda x: (-x[1], -len(x[0]), x[0]))[0][0]
        display_map[s] = best
    return display_map

def main():
    csv_path = r"path\to\your\titles_all.csv"
    output_dir = Path(r"path\to\your\output_dir")
    
    ensure_output_dir(output_dir)
    
    print("开始CSCWD论文标题计量分析...")
    
    df = load_and_preprocess_data(csv_path)
    df['title_norm'] = df['title'].apply(normalize_text)
    
    keyword_freq = compute_keyword_frequencies(df)
    print(f"提取到 {len(keyword_freq)} 个不同关键词")

    display_map = build_stem_display_map(df)

    top_20_keywords = get_top_keywords(keyword_freq, 20)
    top_10_keywords = get_top_keywords(keyword_freq, 10)
    
    readable_top10 = [display_map.get(s, s) for s in top_10_keywords]
    print("Top 10 关键词:", readable_top10)

    trend_df = compute_yearly_keyword_trends(df, top_10_keywords)
    
    cooccurrence = build_cooccurrence_matrix(df, top_20_keywords, display_map)
    
    early_df, recent_df = split_periods(df)
    early_df['title_norm'] = early_df['title'].apply(normalize_text)
    recent_df['title_norm'] = recent_df['title'].apply(normalize_text)
    
    print(f"早期论文数量: {len(early_df)} (2015-2019)")
    print(f"近期论文数量: {len(recent_df)} (2020-2025)")
    

    print("\n开始生成图表...")
    
    # 图1: 年度论文数量
    plot_annual_counts(df, output_dir)
    
    
    # 图2: 共现网络图
    cooccurrence = build_cooccurrence_matrix(df, top_20_keywords, display_map)
    plot_cooccurrence_network(cooccurrence, top_20_keywords, output_dir)
    
    # 图3: 小面板图
    plot_keyword_small_multiples(trend_df, output_dir, display_map)

    plot_heatmap(trend_df, output_dir, display_map)
    
    print("\n开始生成表格...")
    
    # 表1: Top 20关键词
    create_table1_top_keywords(keyword_freq, output_dir, display_map)
    
    # 表2: 时期对比
    create_table2_period_comparison(early_df, recent_df, output_dir, display_map)
    
    # 表3: 增长分析
    create_table3_growth_analysis(early_df, recent_df, output_dir, display_map)
    
    
    print(f"\n分析完成！所有图表已保存到: {output_dir}")
    print(f"总论文数: {len(df)}")
    print(f"年份范围: {df['year'].min()}-{df['year'].max()}")

if __name__ == "__main__":
    main()
