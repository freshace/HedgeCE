import torch
import torch.nn as nn
import torch.nn.functional as F
from model.module import ScaleEmbedding, FilterEmbedding, Encoder


class RegressionModel(nn.Module):
    """
    PRICE 核心模型：两阶段 Transformer 编码器 + MLP 回归头。

    前向传播流程：
        1. Scale Embedding → Scale Encoder：编码 join 直方图和 fanout 分布
        2. Filter Embedding → Filter Encoder：编码表特征和过滤谓词
        3. 取虚拟 token 输出 → 拼接长度特征 → MLP → 拼接 pg_est 和笛卡尔积 → 输出

    参数说明：
        n_join_col: 最大 join 列数
        n_fanout: 最大 fanout 关系数
        n_table: 最大表数
        n_filter_col: 最大过滤列数
        hist_dim: 直方图桶数（默认 40）
        table_dim: 表特征维度（默认 4）
        filter_dim: 过滤特征维度（默认 43）
        n_embd: Transformer 嵌入维度（默认 256）
        n_layers: Transformer 层数（默认 6）
        n_heads: 注意力头数（默认 8）
    """
    def __init__(self, n_join_col, n_fanout, n_table, n_filter_col,
                 hist_dim, table_dim, filter_dim,
                 query_hidden_dim, final_hidden_dim, output_dim,
                 n_embd, n_layers, n_heads, dropout_rate):
        super(RegressionModel, self).__init__()
        self.n_join_col, self.n_fanout, self.n_table, self.n_filter_col = n_join_col, n_fanout, n_table, n_filter_col
        print(f"n_features: {n_join_col + n_fanout + n_table + n_filter_col}!")
        self.hist_dim, self.table_dim, self.filter_dim = hist_dim, table_dim, filter_dim
        self.query_hidden_dim, self.final_hidden_dim, self.output_dim = query_hidden_dim, final_hidden_dim, output_dim
        self.n_embd, self.n_layers, self.n_heads = n_embd, n_layers, n_heads
        self.dropout_rate = dropout_rate

        # 第一阶段：Scale Embedding + Scale Encoder（编码 join 和 fanout 信息）
        self.scale_embedding = ScaleEmbedding(n_join_col, n_fanout, hist_dim, n_embd)
        self.scale_encoder = Encoder(n_embd, n_layers, n_heads, dropout_rate)

        # 第二阶段：Filter Embedding + Filter Encoder（编码表特征和过滤谓词）
        self.filter_embedding = FilterEmbedding(n_join_col, n_fanout, n_table, n_filter_col,
                                          hist_dim, table_dim, filter_dim, n_embd)
        self.filter_encoder = Encoder(n_embd, n_layers, n_heads, dropout_rate)

        # 回归头：长度特征 → MLP → 拼接 pg_est 和笛卡尔积 → 输出
        self.len_net = nn.Linear(4, 16)                              # [J, F, T, C] → 16 维
        self.linear = nn.Linear(n_embd + 16, query_hidden_dim)      # [256+16] → 512
        self.elu = nn.ELU()
        self.output = nn.Linear(query_hidden_dim, output_dim)        # 512 → 1

        self.final_linear1 = nn.Linear(3, final_hidden_dim)          # [output, pg_est, cartesian] → 1024
        self.final_linear2 = nn.Linear(final_hidden_dim, 1)          # 1024 → 1
        self.relu = nn.ReLU()

    def forward(self, x, pg_est_card=None, padding_mask=None, n_join_col=None, n_fanout=None, n_table=None, n_filter_col=None):
        # ---- 第一阶段：Scale Encoder ----
        # x: [batch_size, features_dim]，包含 join 直方图 + fanout 直方图 + 表特征 + 过滤特征
        scale_features = self.scale_embedding(x)                     # → [B, 1+J+F, 256]
        masks1 = padding_mask[:, :1 + self.n_join_col + self.n_fanout] if padding_mask is not None else None
        scaling_output = self.scale_encoder(scale_features, masks1)  # → [B, 1+J+F, 256]

        # ---- 第二阶段：Filter Encoder ----
        filter_features = self.filter_embedding(scaling_output, x)   # → [B, 1+J+F+T+C, 256]
        masks2 = padding_mask[:, :] if padding_mask is not None else None
        filtering_output = self.filter_encoder(filter_features, masks2)  # → [B, 1+J+F+T+C, 256]
        query_output = filtering_output[:, 0, :]                     # 取虚拟 token → [B, 256]

        # ---- 回归头 ----
        # 拼接查询结构特征 [J, F, T, C]，经 MLP 映射
        len_features = torch.cat([n_join_col, n_fanout, n_table, n_filter_col], dim=1)
        len_features = self.len_net(len_features)                    # → [B, 16]

        query_output = self.linear(torch.cat([query_output, len_features], dim=1))  # [B, 272] → [B, 512]
        query_output = self.elu(query_output)
        query_output = F.dropout(query_output, p=self.dropout_rate, training=self.training)
        output = self.output(query_output)                           # [B, 512] → [B, 1]

        # 计算表大小笛卡尔积（所有涉及表的行数之和，作为上界参考）
        table_sizes = []
        bias = self.n_join_col * self.hist_dim + self.n_fanout * self.hist_dim
        for i in range(self.n_table):
            begin, end = bias + i * self.table_dim, bias + (i + 1) * self.table_dim
            table_size = x[:, begin:begin+1]  # 只取表大小（第一个维度），忽略 avi, minsel, ebo
            table_sizes.append(table_size)
        cartesian_product = torch.sum(torch.stack(table_sizes, dim=1), dim=1)

        # 拼接 pg_est 和笛卡尔积，最终输出 log(基数)
        output = self.final_linear1(torch.cat([output, pg_est_card, cartesian_product], dim=1))  # [B, 3] → [B, 1024]
        output = self.relu(output)
        output = F.dropout(output, p=self.dropout_rate, training=self.training)
        output = self.final_linear2(output)                          # [B, 1024] → [B, 1]
        return output
