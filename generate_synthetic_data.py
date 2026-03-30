"""
合成数据集生成器
═══════════════════════════════════════
为 5G 下行调度 LTO 模型生成训练数据。
模拟 MILP 求解器标签，满足约束条件。

数据格式与真实数据集完全一致，可直接用于 baseline_clean.py 训练。
═══════════════════════════════════════
"""

import pickle
import random
import math
import numpy as np
from collections import defaultdict


# ==========================================
# 配置参数
# ==========================================
class Config:
    # 用户数分布
    NUM_USERS_RANGE = (2, 8)        # 每个TTI的用户数
    NUM_USERS_WEIGHTS = [25, 30, 20, 12, 7, 4, 2]  # 2-8个用户的概率权重，2-3个最常见

    # Buffer分布 (bits) - 对数正态分布
    BUFFER_LOG_MEAN = 15.0          # ln(buffer) 均值 ≈ e^15 ≈ 3.3M bits
    BUFFER_LOG_STD = 1.5            # 标准差，产生从几十K到几十M的范围

    # Rank分布
    RANK_VALUES = [1.0, 2.0]
    RANK_WEIGHTS = [0.3, 0.7]       # rank=2 更常见

    # OLLA分布
    OLLA_SU_MEAN = -1.0
    OLLA_SU_STD = 2.0
    OLLA_MU_MEAN = -3.0
    OLLA_MU_STD = 4.0

    # Rate分布 (bits per RBG)
    # SU rate 通常高于 MU rate
    RATE_SU_BASE_RANGE = (5000, 40000)
    RATE_MU_DISCOUNT = (0.4, 0.85)  # MU rate 是 SU rate 的 40%-85%

    # RBG预算
    TOTAL_RBGS = 17                  # 大部分是17

    # Pattern生成
    MAX_MU_USERS = 3                 # MU pattern最多3个用户
    MU_2USER_PROB = 0.7              # MU pattern 2用户的概率 (vs 3用户)


def generate_users(config=Config):
    """生成一组用户及其特征"""
    n_users = random.choices(
        range(config.NUM_USERS_RANGE[0], config.NUM_USERS_RANGE[1] + 1),
        weights=config.NUM_USERS_WEIGHTS
    )[0]

    # 生成不重复的uid (模拟真实数据中uid是小整数)
    all_uids = list(range(0, 32))
    uids = sorted(random.sample(all_uids, n_users))

    user_features = {}
    for uid in uids:
        buffer_bits = np.exp(np.random.normal(config.BUFFER_LOG_MEAN, config.BUFFER_LOG_STD))
        buffer_bits = max(8000, min(50_000_000, buffer_bits))  # 限制在合理范围

        rank = random.choices(config.RANK_VALUES, config.RANK_WEIGHTS)[0]
        olla_su = np.random.normal(config.OLLA_SU_MEAN, config.OLLA_SU_STD)
        olla_su = np.clip(olla_su, -10.0, 5.0)
        olla_mu = np.random.normal(config.OLLA_MU_MEAN, config.OLLA_MU_STD)
        olla_mu = np.clip(olla_mu, -15.0, 5.0)

        user_features[str(uid)] = {
            'buffer_bits': float(buffer_bits),
            'rank': float(rank),
            'olla_su': float(olla_su),
            'olla_mu': float(olla_mu),
        }

    return uids, user_features


def generate_su_rate(config=Config):
    """生成SU模式下每RBG的传输速率"""
    return random.uniform(*config.RATE_SU_BASE_RANGE)


def generate_mu_rate(su_rate, config=Config):
    """生成MU模式下每RBG的传输速率 (通常低于SU)"""
    discount = random.uniform(*config.RATE_MU_DISCOUNT)
    return su_rate * discount


def generate_patterns(uids, user_features, config=Config):
    """
    为一组用户生成候选pattern列表。

    规则:
    - 每个用户生成1个SU pattern
    - 每个用户生成1个单用户MU pattern (rate较低)
    - 如果用户数>=2，生成若干多用户MU pattern
    """
    patterns = []
    uid_su_rates = {}  # 记录每个用户的SU rate

    # 1. 为每个用户生成SU pattern
    for uid in uids:
        su_rate = generate_su_rate(config)
        uid_su_rates[uid] = su_rate
        req_rbg = user_features[str(uid)]['buffer_bits'] / su_rate
        patterns.append({
            'is_su': 1,
            'users': [{
                'uid': str(uid),
                'rate': float(su_rate),
                'req_rbg': float(req_rbg),
            }],
            'pattern_id': len(patterns),
        })

    # 2. 为每个用户生成单用户MU pattern
    for uid in uids:
        mu_rate = generate_mu_rate(uid_su_rates[uid], config)
        req_rbg = user_features[str(uid)]['buffer_bits'] / mu_rate
        patterns.append({
            'is_su': 0,
            'users': [{
                'uid': str(uid),
                'rate': float(mu_rate),
                'req_rbg': float(req_rbg),
            }],
            'pattern_id': len(patterns),
        })

    # 3. 生成多用户MU pattern (2-3个用户)
    if len(uids) >= 2:
        # 生成的数量与用户数相关
        n_mu_patterns = random.randint(len(uids) // 2, len(uids) * 2)
        n_mu_patterns = min(n_mu_patterns, 30)  # 上限

        for _ in range(n_mu_patterns):
            if random.random() < config.MU_2USER_PROB or len(uids) < 3:
                n_users_in_pattern = 2
            else:
                n_users_in_pattern = 3
            n_users_in_pattern = min(n_users_in_pattern, len(uids))

            selected_uids = random.sample(uids, n_users_in_pattern)
            users_in_pattern = []
            for uid in selected_uids:
                # MU多用户时rate进一步降低
                mu_rate = generate_mu_rate(uid_su_rates[uid], config)
                mu_rate *= random.uniform(0.5, 1.0)  # 额外衰减
                mu_rate = max(500, mu_rate)
                req_rbg = user_features[str(uid)]['buffer_bits'] / mu_rate
                users_in_pattern.append({
                    'uid': str(uid),
                    'rate': float(mu_rate),
                    'req_rbg': float(req_rbg),
                })
            patterns.append({
                'is_su': 0,
                'users': users_in_pattern,
                'pattern_id': len(patterns),
            })

    # 限制pattern总数在合理范围
    if len(patterns) > 48:
        # 保留所有SU pattern，随机裁剪MU pattern
        su_patterns = [p for p in patterns if p['is_su'] == 1]
        mu_patterns = [p for p in patterns if p['is_su'] == 0]
        random.shuffle(mu_patterns)
        patterns = su_patterns + mu_patterns[:48 - len(su_patterns)]
        # 重新编号
        for i, p in enumerate(patterns):
            p['pattern_id'] = i

    return patterns, uid_su_rates


def solve_labels_greedy(patterns, user_features, total_rbgs, uid_su_rates):
    """
    用贪心+优化策略生成标签，模拟MILP求解器的行为。

    策略: 最大化加权buffer清空效率
    - 优先选择能让用户"刚好清完"的pattern (避免浪费)
    - 其次选择单位RBG buffer清空量最大的pattern
    - 尊重SU/MU互斥约束
    """
    n_patterns = len(patterns)
    budget = int(total_rbgs)

    # 预计算每个pattern的效用
    pattern_info = []
    for i, p in enumerate(patterns):
        total_rate = sum(u['rate'] for u in p['users'])
        total_buffer = sum(user_features[u['uid']]['buffer_bits'] for u in p['users'])
        # 每RBG能清的buffer量
        efficiency = total_rate
        # 清完所有用户需要的RBG数
        max_req = max(u['req_rbg'] for u in p['users'])
        # 用户数奖励 (MU服务多用户时有额外价值)
        user_bonus = len(p['users']) * 0.1

        pattern_info.append({
            'index': i,
            'efficiency': efficiency,
            'max_req': max_req,
            'total_buffer': total_buffer,
            'user_bonus': user_bonus,
            'is_su': p['is_su'],
            'uids': set(u['uid'] for u in p['users']),
        })

    # 多种策略生成候选解，选最优
    best_solution = None
    best_score = -1

    for strategy in range(5):
        selected = []
        allocated_rbgs = {}
        remaining_budget = budget
        user_mode = {}  # uid -> 'su' or 'mu'，用于互斥检查
        user_served_bits = defaultdict(float)  # 已服务的bits

        # 排序策略
        if strategy == 0:
            # 效率优先
            order = sorted(range(n_patterns), key=lambda i: pattern_info[i]['efficiency'], reverse=True)
        elif strategy == 1:
            # 优先能清完的pattern (req_rbg <= budget)
            order = sorted(range(n_patterns),
                           key=lambda i: (min(pattern_info[i]['max_req'], budget) <= budget,
                                          pattern_info[i]['efficiency']),
                           reverse=True)
        elif strategy == 2:
            # buffer加权效率
            order = sorted(range(n_patterns),
                           key=lambda i: pattern_info[i]['efficiency'] * (1 + pattern_info[i]['user_bonus']),
                           reverse=True)
        elif strategy == 3:
            # 优先SU（通常rate更高）
            order = sorted(range(n_patterns),
                           key=lambda i: (pattern_info[i]['is_su'],
                                          pattern_info[i]['efficiency']),
                           reverse=True)
        else:
            # 随机打乱
            order = list(range(n_patterns))
            random.shuffle(order)

        for idx in order:
            if remaining_budget <= 0:
                break

            p = patterns[idx]
            info = pattern_info[idx]

            # SU/MU互斥检查
            is_su = p['is_su']
            conflict = False
            for u in p['users']:
                uid = u['uid']
                if uid in user_mode:
                    if (is_su and user_mode[uid] == 'mu') or (not is_su and user_mode[uid] == 'su'):
                        conflict = True
                        break
            if conflict:
                continue

            # 计算最优分配RBG数
            # 考虑用户剩余buffer
            effective_reqs = []
            for u in p['users']:
                uid = u['uid']
                remaining_buffer = user_features[uid]['buffer_bits'] - user_served_bits[uid]
                if remaining_buffer <= 0:
                    continue
                req = math.ceil(remaining_buffer / u['rate'])
                effective_reqs.append(req)

            if not effective_reqs:
                continue

            # 分配RBG: 取用户中最大需求，但不超过剩余预算
            ideal_k = max(effective_reqs)
            k = min(ideal_k, remaining_budget)
            k = max(1, min(17, k))

            selected.append(idx)
            allocated_rbgs[idx] = k
            remaining_budget -= k

            # 更新用户服务状态
            mode = 'su' if is_su else 'mu'
            for u in p['users']:
                uid = u['uid']
                user_served_bits[uid] += u['rate'] * k
                if uid not in user_mode:
                    user_mode[uid] = mode

        # 评估这个解的质量
        total_cleared = 0
        total_remaining = 0
        for uid_str, uf in user_features.items():
            buf = uf['buffer_bits']
            served = user_served_bits[uid_str]
            remaining = max(0, buf - served)
            total_remaining += remaining
            if remaining == 0:
                total_cleared += 1

        # 分数: 清完的用户数 * 大权重 + 减少的buffer比例
        total_buffer = sum(uf['buffer_bits'] for uf in user_features.values())
        score = total_cleared * 1000 + (1 - total_remaining / max(1, total_buffer)) * 100

        if score > best_score:
            best_score = score
            best_solution = (selected, allocated_rbgs)

    # 生成labels
    labels = []
    selected_set = set(best_solution[0]) if best_solution else set()
    alloc_map = best_solution[1] if best_solution else {}

    for i in range(n_patterns):
        if i in selected_set:
            labels.append({
                'is_selected': 1,
                'allocated_rbg': alloc_map[i],
            })
        else:
            labels.append({
                'is_selected': 0,
                'allocated_rbg': 0,
            })

    return labels


def generate_one_sample(config=Config):
    """生成一个完整的训练样本"""
    uids, user_features = generate_users(config)
    patterns, uid_su_rates = generate_patterns(uids, user_features, config)

    total_rbgs = config.TOTAL_RBGS
    # 少量样本RBG为18
    if random.random() < 0.1:
        total_rbgs = 18

    labels = solve_labels_greedy(patterns, user_features, total_rbgs, uid_su_rates)

    # 验证约束
    total_alloc = sum(l['allocated_rbg'] for l in labels)
    assert total_alloc <= total_rbgs, f"RBG分配超预算: {total_alloc} > {total_rbgs}"

    sample = {
        'metadata': {
            'cell_id': 0,
            'total_avail_rbgs': float(total_rbgs),
            'timestamp': 'synthetic',
        },
        'user_features': user_features,
        'pattern_features': patterns,
        'labels': labels,
    }
    return sample


def validate_sample(sample):
    """验证样本格式和约束正确性"""
    pf = sample['pattern_features']
    lb = sample['labels']
    uf = sample['user_features']
    budget = sample['metadata']['total_avail_rbgs']

    assert len(pf) == len(lb), "pattern和label数量不一致"

    total_rbg = 0
    selected_uids_su = set()
    selected_uids_mu = set()

    for i, (p, l) in enumerate(zip(pf, lb)):
        if l['is_selected'] == 1:
            assert 1 <= l['allocated_rbg'] <= 17, f"RBG分配异常: {l['allocated_rbg']}"
            total_rbg += l['allocated_rbg']

            for u in p['users']:
                assert u['uid'] in uf, f"用户 {u['uid']} 不在user_features中"
                if p['is_su']:
                    selected_uids_su.add(u['uid'])
                else:
                    selected_uids_mu.add(u['uid'])
        else:
            assert l['allocated_rbg'] == 0, "未选中pattern的RBG应为0"

    assert total_rbg <= budget, f"总RBG {total_rbg} 超预算 {budget}"

    # SU/MU互斥检查
    conflict = selected_uids_su & selected_uids_mu
    assert len(conflict) == 0, f"SU/MU互斥冲突: {conflict}"

    return True


def compute_dataset_stats(dataset):
    """计算并打印数据集统计信息"""
    n_users_list = []
    n_patterns_list = []
    n_selected_list = []
    k_values = []
    total_rbg_list = []
    buffer_list = []

    for s in dataset:
        n_users_list.append(len(s['user_features']))
        n_patterns_list.append(len(s['pattern_features']))
        selected = [l for l in s['labels'] if l['is_selected'] == 1]
        n_selected_list.append(len(selected))
        for l in selected:
            k_values.append(l['allocated_rbg'])
        total_rbg_list.append(sum(l['allocated_rbg'] for l in s['labels']))
        for uf in s['user_features'].values():
            buffer_list.append(uf['buffer_bits'])

    print(f"\n{'='*60}")
    print(f"数据集统计")
    print(f"{'='*60}")
    print(f"样本数: {len(dataset)}")
    print(f"用户数: mean={np.mean(n_users_list):.1f}, "
          f"min={min(n_users_list)}, max={max(n_users_list)}")
    print(f"Pattern数: mean={np.mean(n_patterns_list):.1f}, "
          f"min={min(n_patterns_list)}, max={max(n_patterns_list)}")
    print(f"被选Pattern数: mean={np.mean(n_selected_list):.1f}, "
          f"min={min(n_selected_list)}, max={max(n_selected_list)}")
    print(f"总分配RBG: mean={np.mean(total_rbg_list):.1f}, "
          f"min={min(total_rbg_list)}, max={max(total_rbg_list)}")
    print(f"Buffer (bits): mean={np.mean(buffer_list):.0f}, "
          f"median={np.median(buffer_list):.0f}")

    if k_values:
        print(f"\nK值分布:")
        k_counts = defaultdict(int)
        for k in k_values:
            k_counts[k] += 1
        total_k = len(k_values)
        for k in sorted(k_counts.keys()):
            print(f"  K={k:2d}: {k_counts[k]:6d} ({100*k_counts[k]/total_k:5.1f}%)")

    print(f"{'='*60}\n")


def generate_dataset(n_samples, output_path, config=Config):
    """生成完整数据集并保存"""
    print(f"开始生成 {n_samples} 个样本...")
    dataset = []
    failed = 0

    for i in range(n_samples):
        if (i + 1) % 10000 == 0:
            print(f"  进度: {i+1}/{n_samples} ({100*(i+1)/n_samples:.0f}%)")
        try:
            sample = generate_one_sample(config)
            validate_sample(sample)
            dataset.append(sample)
        except Exception as e:
            failed += 1
            if failed < 5:
                print(f"  警告: 样本生成失败 ({e}), 重试...")
            # 重试
            try:
                sample = generate_one_sample(config)
                validate_sample(sample)
                dataset.append(sample)
            except:
                failed += 1

    print(f"生成完成: {len(dataset)} 个有效样本, {failed} 个失败")

    # 打印统计
    compute_dataset_stats(dataset)

    # 保存
    with open(output_path, 'wb') as f:
        pickle.dump(dataset, f)
    print(f"数据集已保存到: {output_path}")

    return dataset


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_samples', type=int, default=50000, help='样本数量')
    parser.add_argument('--output', type=str, default='./synthetic_dataset.pkl', help='输出路径')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    generate_dataset(args.n_samples, args.output)
