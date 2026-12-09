import numpy as np
import copy

from Join_scheme.join_graph import process_condition, get_join_hyper_graph, parse_query_all_join, \
    get_equivalent_key_group
from BayesCard.Evaluation.cardinality_estimation import timestamp_transorform, construct_table_query
from Sampling.load_sample import load_sample_imdb_one_query
#from Sampling.sample_on_the_fly import sample_on_the_fly
from Join_scheme.factor import Factor, Group_Factor


class Bound_ensemble:
    """
    This the class where we store all the trained models and perform inference on the bound.
    """
    def __init__(self, table_buckets, schema, n_dim_dist=1, ground_truth_factors_no_filter=None, SPERCENTAGE=None,
                 query_sample_location=None, bns=None, null_value=None, db_conn_kwargs=None):
        """
        The current implementation is a bit hacky, that some features are hardcoded to the
            STATS-CEB and IMDB-JOB workload.
        :param table_buckets: [of type dict of Table_bucket] contain all MVF information
                              (see data_prepare.generate_table_buckets for more information)
        :param schema: the schema of the database (see Schemas)
        :param n_dim_dist: corresponding to section 5.1 of the paper (the Bayesian decomposition of multidimensional
                           data distribution.)
                           Currently, this only supports 1 (independent) or 2 (tree-structure Bayesian factorization).
        :param ground_truth_factors_no_filter: In the case where a table has no filter (which is very common),
                                               we can just load the pre-computed data distribution.
        :param SPERCENTAGE: The sampling rate the training data.
        :param query_sample_location: The location of stored sample: this is a bit hacky, we should make it
                                      online sampling. Set to None if you are using BN.
        :param bns: The diction of bayesian network. Set to None if you are using sampling.
        :param null_value: the percentage of na values.
        """
        self.table_buckets = table_buckets
        self.schema = schema
        self.n_dim_dist = n_dim_dist
        assert n_dim_dist in [1, 2], f"got n_dim_dist to be {n_dim_dist}, we can only support it to be 1 or 2"
        self.all_join_conds = None
        self.ground_truth_factors_no_filter = ground_truth_factors_no_filter
        self.SPERCENTAGE = SPERCENTAGE
        self.query_sample_location = query_sample_location
        from Join_scheme.data_prepare import identify_key_values
        self.all_keys, self.equivalent_keys = identify_key_values(schema)
        self.bns = bns
        self.null_value = null_value
        self.db_conn_kwargs = db_conn_kwargs

    def parse_query_simple(self, query):
        """
        If your selection query contains no aggregation and nested sub-queries, you can use this function to parse a
        join query. Otherwise, use parse_query function.
        """
        if not self.bns:
            # this is a hack, since we currently only implemented the bayescard and sampling for single table estimate
            tables_all, join_cond, join_keys = parse_query_all_join(query)
            table_filters = dict()
            return tables_all, table_filters, join_cond, join_keys

        query = query.replace(" where ", " WHERE ")
        query = query.replace(" as ", " AS ")
        query = query.replace(" from ", " FROM ")
        query = query.replace(" and ", " AND ")
        query = query.split(";")[0]
        query = query.strip()
        tables_all = {}
        join_cond = []
        table_query = {}
        join_keys = {}
        key_filters = {}
        if " WHERE " in query:
            tables_str = query.split(" WHERE ", 1)[0].split(" FROM ")[-1]
            where_part = query.split(" WHERE ", 1)[1].strip()
            conditions = [c for c in where_part.split(" AND ") if c.strip()] if where_part else []
        else:
            tables_str = query.split(" FROM ")[-1]
            conditions = []
        for table_str in tables_str.split(","):
            table_str = table_str.strip()
            if " AS " in table_str:
                tables_all[table_str.split(" AS ")[-1]] = table_str.split(" AS ")[0]
            else:
                tables_all[table_str.split(" ")[-1]] = table_str.split(" ")[0]

        def _strip_outer_parens(s):
            s = s.strip()
            while s.startswith("(") and s.endswith(")"):
                depth = 0
                balanced = True
                for idx_c, ch in enumerate(s):
                    if ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                        if depth == 0 and idx_c < len(s) - 1:
                            balanced = False
                            break
                if balanced and depth == 0:
                    s = s[1:-1].strip()
                else:
                    break
            return s

        # processing conditions
        for cond in conditions:
            cond = _strip_outer_parens(cond)
            if not cond:
                continue
            table, cond, join, join_key = process_condition(cond, tables_all)
            if not join:
                attr = cond[0]
                op = cond[1]
                value = cond[2]
                if "Date" in attr:
                    if isinstance(value, str) and "::timestamp" in value:
                        value = timestamp_transorform(value.strip().split("::timestamp")[0])
                    elif isinstance(value, (int, float)):
                        pass
                    else:
                        try:
                            value = int(value)
                        except (ValueError, TypeError):
                            pass
                # Intercept filter predicates on join key columns so they evaluate against raw keys -> bin weights
                matched_key = None
                if attr in self.all_keys:
                    matched_key = attr
                else:
                    al = attr.lower()
                    for k in self.all_keys:
                        if k.lower() == al:
                            matched_key = k
                            break
                if matched_key is not None and table in self.table_buckets and hasattr(self.table_buckets[table], "key_bin_maps") and matched_key in self.table_buckets[table].key_bin_maps:
                    key_filters.setdefault(table, []).append((matched_key, op, value))
                    continue
                if table not in table_query:
                    table_query[table] = dict()
                succeed = construct_table_query(self.bns[table], table_query[table], attr, op, value)
                if not succeed:
                    self._last_key_filters = {}
                    return None, None, None, None
            else:
                join_cond.append(cond)
                for tab in join_key:
                    resolved_key = join_key[tab]
                    if tab in self.bns and self.bns[tab] is not None:
                        bn = self.bns[tab]
                        if resolved_key not in bn.domain and resolved_key not in bn.attr_type:
                            all_attrs = set(list(bn.domain.keys()) + list(bn.attr_type.keys()))
                            matched = [k for k in all_attrs if k.lower() == resolved_key.lower()]
                            if matched:
                                resolved_key = matched[0]
                    if tab in join_keys:
                        join_keys[tab].add(resolved_key)
                    else:
                        join_keys[tab] = set([resolved_key])

        self._last_key_filters = key_filters
        return tables_all, table_query, join_cond, join_keys

    def _compute_key_filter_weights(self, table, key_attr, op, value):
        kmap = self.table_buckets[table].key_bin_maps[key_attr]
        u_vals = kmap["vals"]
        u_bins = kmap["bins"]
        counts = kmap["counts"]
        bin_totals = kmap["bin_totals"]
        if op in ("in", "IN"):
            vset = np.asarray([int(v) for v in (value if isinstance(value, (list, tuple, set)) else [value])], dtype=np.int64)
            mask = np.isin(u_vals, vset)
        else:
            vnum = float(value[0] if isinstance(value, (list, tuple)) else value)
            if op in ("=", "=="):
                mask = u_vals == vnum
            elif op in ("!=", "<>"):
                mask = u_vals != vnum
            elif op == "<":
                mask = u_vals < vnum
            elif op == "<=":
                mask = u_vals <= vnum
            elif op == ">":
                mask = u_vals > vnum
            elif op == ">=":
                mask = u_vals >= vnum
            else:
                mask = np.ones_like(u_vals, dtype=bool)
        matched_per_bin = np.bincount(u_bins[mask], weights=counts[mask], minlength=len(bin_totals))
        weights = np.divide(matched_per_bin, bin_totals, out=np.zeros_like(bin_totals), where=bin_totals > 0)
        overall_frac = float(np.sum(matched_per_bin)) / max(float(np.sum(bin_totals)), 1.0)
        return weights, overall_frac

    def get_all_id_conidtional_distribution_sample(self, query_str, query_file_name, tables_alias, join_keys):
        if self.query_sample_location is not None:
            return load_sample_imdb_one_query(self.table_buckets, tables_alias, query_file_name, join_keys,
                                              self.ground_truth_factors_no_filter, self.SPERCENTAGE,
                                              self.query_sample_location)
        #else:
         #   return sample_on_the_fly(query_str, self.table_buckets, tables_alias, self.ground_truth_factors_no_filter,
          #                           self.SPERCENTAGE, self.equivalent_keys, self.db_conn_kwargs)

    def _apply_key_filters_to_factor(self, table, id_attrs, probs, key_filters):
        if not key_filters or table not in key_filters:
            return probs
        out = probs.copy()
        for (kf_attr, op, val) in key_filters[table]:
            weights, overall_frac = self._compute_key_filter_weights(table, kf_attr, op, val)
            if kf_attr in id_attrs:
                ax = id_attrs.index(kf_attr)
                if out.ndim == 1:
                    out = out * weights
                elif ax == 0:
                    out = out * weights[:, None]
                else:
                    out = out * weights[None, :]
            else:
                out = out * overall_frac
        return out

    def get_all_id_conidtional_distribution_bn(self, table_queries, join_keys, equivalent_group, key_filters=None):
        res = dict()
        for table in sorted(join_keys):
            key_attrs = sorted(join_keys[table])
            if table in table_queries:
                table_query = copy.deepcopy(table_queries[table])
            else:
                table_query = {}
            id_attrs, probs = self.bns[table].query_id_prob(table_query, key_attrs)
            probs = self._apply_key_filters_to_factor(table, id_attrs, probs, key_filters)
            new_id_attrs = []
            for K in id_attrs:
                for PK in equivalent_group:
                    if K in equivalent_group[PK]:
                        new_id_attrs.append(PK)
            assert len(new_id_attrs) == len(id_attrs)
            res[table] = Factor(variables=id_attrs, pdfs=probs, equivalent_variables=new_id_attrs)
        return res

    def _evaluate_1d_elimination(self, table_queries, join_keys, equivalent_group, key_filters=None):
        """1D key-group elimination fallback for n_dim_dist==1 or tables with >=3 active join keys."""
        # Collect per-(table, key) 1D vectors & global selectivity scale from any non-joined key filters
        table_key_vecs = dict()
        table_selectivity = dict()
        for table in join_keys:
            tq = table_queries.get(table, {})
            # Compute unjoined key-filter fraction & per-key weights
            unjoined_scale = 1.0
            joined_w = dict()
            if key_filters and table in key_filters:
                for (kf_attr, op, val) in key_filters[table]:
                    w, frac = self._compute_key_filter_weights(table, kf_attr, op, val)
                    if kf_attr in join_keys[table]:
                        joined_w[kf_attr] = joined_w.get(kf_attr, np.ones_like(w)) * w
                    else:
                        unjoined_scale *= frac
            table_key_vecs[table] = dict()
            for key in join_keys[table]:
                _, p1 = self.bns[table].query_id_prob(copy.deepcopy(tq), [key])
                if key in joined_w:
                    p1 = p1 * joined_w[key]
                p1 = p1 * unjoined_scale
                table_key_vecs[table][key] = p1
            # Fraction of rows surviving relative to unconstrained table (for multi-group table scaling)
            max_sum = max((float(np.sum(v)) for v in table_key_vecs[table].values()), default=0.0)
            table_selectivity[table] = max_sum / max(float(self.bns[table].nrows), 1.0)

        # Eliminate each equivalent key group using 1D FactorJoin bound
        res_groups = []
        for group, keys in equivalent_group.items():
            all_probs = []
            all_modes = []
            bridge_tables = []
            for key in keys:
                table = key.split(".")[0]
                if table in table_key_vecs and key in table_key_vecs[table]:
                    all_probs.append(table_key_vecs[table][key])
                    all_modes.append(self.table_buckets[table].oned_bin_modes[key])
                    bridge_tables.append(table)
            if not all_probs:
                continue
            g_bound = float(self.compute_bound_oned(all_probs, all_modes, return_factor=False))
            res_groups.append((group, g_bound, bridge_tables))
        if not res_groups:
            return 1.0
        # Combine connected groups through bridging tables (product over groups normalized by bridging table sel/nrows)
        total = res_groups[0][1]
        seen_tables = set(res_groups[0][2])
        for _, g_bound, btables in res_groups[1:]:
            overlap = [t for t in btables if t in seen_tables]
            if overlap:
                bt = overlap[0]
                denom = max(float(np.sum(list(table_key_vecs[bt].values())[0])), 1.0)
                total = total * (g_bound / denom)
            else:
                total = total * g_bound
            seen_tables.update(btables)
        return max(float(total), 1.0)

    def eliminate_one_key_group(self, tables, key_group, factors, relevant_keys):
        """This version only supports 2D distributions (i.e. the distribution learned with tree-structured PGM)"""
        rest_group = None
        rest_group_cardinalty = 0
        eliminated_tables = []
        rest_group_tables = []
        for table in sorted(tables):
            assert key_group in factors[table].equivalent_variables
            temp = copy.deepcopy(factors[table].equivalent_variables)
            temp.remove(key_group)
            if len(temp) == 0:
                eliminated_tables.append(table)
            for key in temp:
                if rest_group:
                    assert factors[table].cardinalities[key] == rest_group_cardinalty
                    rest_group_tables.append(table)
                else:
                    rest_group = key
                    rest_group_cardinalty = factors[table].cardinalities[key]
                    rest_group_tables = [table]

        all_probs_eliminated = []
        all_modes_eliminated = []
        for table in eliminated_tables:
            bin_modes = self.table_buckets[table].oned_bin_modes[relevant_keys[key_group][table]]
            all_probs_eliminated.append(factors[table].pdfs)
            all_modes_eliminated.append(np.minimum(bin_modes, factors[table].pdfs))
        if rest_group:
            new_factor_pdf = np.zeros(rest_group_cardinalty)
        else:
            return self.compute_bound_oned(all_probs_eliminated, all_modes_eliminated)

        for i in range(rest_group_cardinalty):
            rest_group_probs_eliminated = []
            rest_group_modes_eliminated = []
            for table in rest_group_tables:

                idx_f = factors[table].equivalent_variables.index(key_group)
                k_elim = relevant_keys[key_group][table]
                k_rest = relevant_keys[rest_group][table]
                tb = self.table_buckets[table]
                pair_map = getattr(tb, "twod_bin_modes_pair", None)
                if pair_map is not None and (k_elim, k_rest) in pair_map:
                    pair_modes = pair_map[(k_elim, k_rest)]  # shape: (bsize_elim, bsize_rest)
                    if idx_f == 0:
                        prob_vec = factors[table].pdfs[:, i]
                    else:
                        prob_vec = factors[table].pdfs[i, :]
                    rest_group_probs_eliminated.append(prob_vec)
                    rest_group_modes_eliminated.append(np.minimum(pair_modes[:, i], prob_vec))
                else:
                    idx_b = tb.id_attributes.index(k_elim)
                    bin_modes = tb.twod_bin_modes[k_elim]
                    if idx_f == 0 and idx_b == 0:
                        rest_group_probs_eliminated.append(factors[table].pdfs[:, i])
                        rest_group_modes_eliminated.append(np.minimum(bin_modes[:, i], factors[table].pdfs[:, i]))
                    elif idx_f == 0 and idx_b == 1:
                        rest_group_probs_eliminated.append(factors[table].pdfs[:, i])
                        rest_group_modes_eliminated.append(np.minimum(bin_modes[i, :], factors[table].pdfs[:, i]))
                    elif idx_f == 1 and idx_b == 0:
                        rest_group_probs_eliminated.append(factors[table].pdfs[i, :])
                        rest_group_modes_eliminated.append(np.minimum(bin_modes[:, i], factors[table].pdfs[i, :]))
                    else:
                        rest_group_probs_eliminated.append(factors[table].pdfs[i, :])
                        rest_group_modes_eliminated.append(np.minimum(bin_modes[i, :], factors[table].pdfs[i, :]))
            new_factor_pdf[i] = self.compute_bound_oned(all_probs_eliminated + rest_group_probs_eliminated,
                                                        all_modes_eliminated + rest_group_modes_eliminated)

        for table in rest_group_tables:
            factors[table] = Factor(variables=[rest_group], pdfs=new_factor_pdf, equivalent_variables=[rest_group])

        return None

    def compute_bound_oned(self, all_probs, all_modes, return_factor=False):
        temp_all_modes = []
        for i in range(len(all_modes)):
            temp_all_modes.append(np.minimum(all_probs[i], all_modes[i]))
        all_probs = np.stack(all_probs, axis=0)
        temp_all_modes = np.stack(temp_all_modes, axis=0)
        multiplier = np.prod(temp_all_modes, axis=0)
        non_zero_idx = np.where(multiplier != 0)[0]
        if len(non_zero_idx) == 0:
            if return_factor:
                return np.zeros(multiplier.shape), multiplier
            return 0.0
        min_number = np.amin(all_probs[:, non_zero_idx] / temp_all_modes[:, non_zero_idx], axis=0)
        if return_factor:
            new_probs = np.zeros(multiplier.shape)
            new_probs[non_zero_idx] = multiplier[non_zero_idx] * min_number
            return new_probs, multiplier
        else:
            multiplier[non_zero_idx] = multiplier[non_zero_idx] * min_number
            return np.sum(multiplier)

    def get_optimal_elimination_order(self, equivalent_group, join_keys, factors):
        cardinalities = dict()
        lengths = dict()
        tables_involved = dict()
        relevant_keys = dict()
        for group in sorted(equivalent_group):
            relevant_keys[group] = dict()
            lengths[group] = len(equivalent_group[group])
            cardinalities[group] = []
            tables_involved[group] = set([])
            for keys in sorted(equivalent_group[group]):
                for table in sorted(join_keys):
                    if keys in join_keys[table]:
                        cardinalities[group].append(len(join_keys[table]))
                        tables_involved[group].add(table)
                        variables = factors[table].variables
                        variables[variables.index(keys)] = group
                        factors[table].variables = variables
                        relevant_keys[group][table] = keys
                        break
            cardinalities[group] = np.asarray(cardinalities[group])

        optimal_order = sorted(
            equivalent_group.keys(),
            key=lambda g: (
                int(np.max(cardinalities[g])),
                int(np.sum(cardinalities[g] == np.max(cardinalities[g]))),
                lengths[g],
                g,
            ),
        )
        return optimal_order, tables_involved, relevant_keys

    def get_cardinality_bound_one(self, query_str, query_name=None):
        tables_all, table_queries, join_cond, join_keys = self.parse_query_simple(query_str)
        if tables_all is None:
            print("parse query not successful: ", query_str)
            return 1.0
        key_filters = getattr(self, "_last_key_filters", {})
        if len(tables_all) == 1 or len(join_keys) == 0:
            tname = next(iter(tables_all.values()))
            tq = table_queries.get(tname, {})
            est = self.bns[tname].query(copy.deepcopy(tq))
            if key_filters and tname in key_filters:
                for (kf_attr, op, val) in key_filters[tname]:
                    _, frac = self._compute_key_filter_weights(tname, kf_attr, op, val)
                    est *= frac
            return max(float(est), 1.0)
        equivalent_group = get_join_hyper_graph(join_keys, self.equivalent_keys)
        if self.bns and (self.n_dim_dist == 1 or any(len(v) >= 3 for v in join_keys.values()) or any(len(v) > 2 for v in [factors_k for factors_k in join_keys.values()])):
            return self._evaluate_1d_elimination(table_queries, join_keys, equivalent_group, key_filters=key_filters)
        if self.bns:
            conditional_factors = self.get_all_id_conidtional_distribution_bn(
                table_queries, join_keys, equivalent_group, key_filters=key_filters
            )
        else:
            conditional_factors = self.get_all_id_conidtional_distribution_sample(query_str, query_name, tables_all,
                                                                                  join_keys)
        optimal_order, tables_involved, relevant_keys = self.get_optimal_elimination_order(equivalent_group, join_keys,
                                                                                           conditional_factors)
        res = None
        for key_group in optimal_order:
            tables = tables_involved[key_group]
            try:
                res = self.eliminate_one_key_group(tables, key_group, conditional_factors, relevant_keys)
            except AssertionError:
                return self._evaluate_1d_elimination(table_queries, join_keys, equivalent_group, key_filters=key_filters)
        return max(float(res), 1.0) if res is not None else 1.0

    def get_sub_plan_queries_sql(self, query_str, sub_plan_query_str_all, query_name=None):
        tables_all, table_queries, join_cond, join_keys = self.parse_query_simple(query_str)
        equivalent_group, table_equivalent_group, table_key_equivalent_group = get_join_hyper_graph(join_keys,
                                                                                                    self.equivalent_keys)
        cached_sub_queries_sql = dict()
        cached_union_key_group = dict()
        res_sql = []
        for (left_tables, right_tables) in sub_plan_query_str_all:
            assert " " not in left_tables, f"{left_tables} contains more than one tables, violating left deep plan"
            sub_plan_query_list = right_tables.split(" ") + [left_tables]
            sub_plan_query_list.sort()
            sub_plan_query_str = " ".join(sub_plan_query_list)  # get the string name of the sub plan query
            sql_header = "SELECT COUNT(*) FROM "
            for alias in sub_plan_query_list:
                sql_header += (tables_all[alias] + " AS " + alias + ", ")
            sql_header = sql_header[:-2] + " WHERE "
            if " " in right_tables:
                assert right_tables in cached_sub_queries_sql, f"{right_tables} not in cache, input is not ordered"
                right_sql = cached_sub_queries_sql[right_tables]
                right_union_key_group = cached_union_key_group[right_tables]
                if left_tables in table_queries:
                    left_sql = table_queries[left_tables]
                    curr_sql = right_sql + " AND (" + left_sql + ")"
                else:
                    curr_sql = right_sql
                additional_joins, union_key_group = self.get_additional_join_with_table_group(left_tables,
                                                                                              right_union_key_group,
                                                                                              table_equivalent_group,
                                                                                              table_key_equivalent_group)
                for join in additional_joins:
                    curr_sql = curr_sql + " AND " + join
            else:
                curr_sql = ""
                if left_tables in table_queries:
                    curr_sql += ("(" + table_queries[left_tables] + ")")
                if right_tables in table_queries:
                    if curr_sql != "":
                        curr_sql += " AND "
                    curr_sql += ("(" + table_queries[right_tables] + ")")

                additional_joins, union_key_group = self.get_additional_joins_two_tables(left_tables, right_tables,
                                                                                         table_equivalent_group,
                                                                                         table_key_equivalent_group)
                for join in additional_joins:
                    if curr_sql == "":
                        curr_sql += join
                    else:
                        curr_sql = curr_sql + " AND " + join
            cached_sub_queries_sql[sub_plan_query_str] = curr_sql
            cached_union_key_group[sub_plan_query_str] = union_key_group
            res_sql.append(sql_header + curr_sql + ";")
        return res_sql

    def get_cardinality_bound_all(self, query_str, sub_plan_query_str_all, query_name=None, debug=False,
                                  true_card=None):
        """
        Get the cardinality bounds for all sub_plan_queires of a query.
        Note: Due to efficiency, this current version only support left_deep plans (like the one generated by postgres),
              but it can easily support right deep or bushy plans.
        :param query_str: the target query
        :param sub_plan_query_str_all: all sub_plan_queries of the target query,
               it should be sorted by number of the tables in the sub_plan_query
        """
        tables_all, table_queries, join_cond, join_keys = self.parse_query_simple(query_str)
        equivalent_group, table_equivalent_group, table_key_equivalent_group, table_key_group_map = \
            get_equivalent_key_group(join_keys, self.equivalent_keys)
        if self.bns is not None:
            conditional_factors = self.get_all_id_conidtional_distribution_bn(table_queries, join_keys,
                                                                              equivalent_group)
        else:
            conditional_factors = self.get_all_id_conidtional_distribution_sample(query_str, query_name, tables_all,
                                                                                  join_keys)
        cached_sub_queries = dict()
        cardinality_bounds = []
        for i, (left_tables, right_tables) in enumerate(sub_plan_query_str_all):
            assert " " not in left_tables, f"{left_tables} contains more than one tables, violating left deep plan"
            sub_plan_query_list = right_tables.split(" ") + [left_tables]
            sub_plan_query_list.sort()
            sub_plan_query_str = " ".join(sub_plan_query_list)  # get the string name of the sub plan query
            if " " in right_tables:
                assert right_tables in cached_sub_queries, f"{right_tables} not in cache, input is not ordered"
                right_bound_factor = cached_sub_queries[right_tables]
                curr_bound_factor, res = self.join_with_one_table(sub_plan_query_str,
                                                                  left_tables,
                                                                  tables_all,
                                                                  right_bound_factor,
                                                                  conditional_factors[left_tables],
                                                                  table_equivalent_group,
                                                                  table_key_equivalent_group,
                                                                  table_key_group_map,
                                                                  join_cond)
            else:
                curr_bound_factor, res = self.join_two_tables(sub_plan_query_str,
                                                              left_tables,
                                                              right_tables,
                                                              tables_all,
                                                              conditional_factors,
                                                              join_keys,
                                                              table_equivalent_group,
                                                              table_key_equivalent_group,
                                                              table_key_group_map,
                                                              join_cond)
            cached_sub_queries[sub_plan_query_str] = curr_bound_factor
            res = max(res, 1)
            if debug:
                if true_card[i] == -1:
                    error = "NA"
                else:
                    error = max(res / true_card[i], true_card[i] / res)
            cardinality_bounds.append(res)
        return cardinality_bounds

    def join_with_one_table(self, sub_plan_query_str, left_table, tables_all, right_bound_factor, cond_factor_left,
                            table_equivalent_group, table_key_equivalent_group, table_key_group_map, join_cond):
        """
        Get the cardinality bound by joining the left_table with the seen right_tables
        :param left_table:
        :param right_tables:
        """
        equivalent_key_group, union_key_group_set, union_key_group, new_join_cond = \
            self.get_join_keys_with_table_group(left_table, right_bound_factor, tables_all, table_equivalent_group,
                                                table_key_equivalent_group, table_key_group_map, join_cond)
        bin_mode_left = self.table_buckets[tables_all[left_table]].oned_bin_modes
        bin_mode_right = right_bound_factor.bin_modes
        key_group_pdf = dict()
        key_group_bin_mode = dict()
        new_union_key_group = dict()
        new_na_values = dict()
        right_variables = right_bound_factor.variables
        new_variables = copy.deepcopy(right_variables)
        res = right_bound_factor.tables_size
        for key_group in equivalent_key_group:
            all_pdfs = [cond_factor_left.pdfs[key] * cond_factor_left.table_len * cond_factor_left.na_values[key]
                        for key in equivalent_key_group[key_group]["left"]]
            all_bin_modes = [bin_mode_left[key] for key in equivalent_key_group[key_group]["left"]]
            for key in equivalent_key_group[key_group]["left"]:
                new_variables[key] = key_group
            for key in equivalent_key_group[key_group]["right"]:
                if key in right_bound_factor.pdfs:
                    new_variables[key] = key_group
                    all_pdfs.append(right_bound_factor.pdfs[key] * res * right_bound_factor.na_values[key])
                    all_bin_modes.append(bin_mode_right[key])
                else:
                    key = right_variables[key]
                    all_pdfs.append(right_bound_factor.pdfs[key] * res * right_bound_factor.na_values[key])
                    all_bin_modes.append(bin_mode_right[key])

            new_pdf, new_bin_mode = self.compute_bound_oned(all_pdfs, all_bin_modes, return_factor=True)
            res = np.sum(new_pdf)
            if res == 0:
                res = 10.0
                new_pdf[-1] = 1
                key_group_pdf[key_group] = new_pdf
            else:
                key_group_pdf[key_group] = new_pdf / res
            key_group_bin_mode[key_group] = new_bin_mode
            new_union_key_group[key_group] = [key_group]
            new_na_values[key_group] = 1

        for group in union_key_group:
            if group not in new_union_key_group:
                new_union_key_group[group] = []
            for table, keys in union_key_group[group]:
                for key in keys:
                    new_union_key_group[group].append(key)
                    if table == "left":
                        key_group_pdf[key] = cond_factor_left.pdfs[key]
                        key_group_bin_mode[key] = self.table_buckets[tables_all[left_table]].oned_bin_modes[key]
                        new_na_values[key] = cond_factor_left.na_values[key]
                    else:
                        key_group_pdf[key] = right_bound_factor.pdfs[key]
                        key_group_bin_mode[key] = right_bound_factor.bin_modes[key]
                        new_na_values[key] = right_bound_factor.na_values[key]

        new_factor = Group_Factor(sub_plan_query_str, res, new_variables, key_group_pdf, key_group_bin_mode,
                                  union_key_group_set, new_union_key_group, new_na_values, new_join_cond)
        return new_factor, res

    def get_join_keys_with_table_group(self, left_table, right_bound_factor, tables_all, table_equivalent_group,
                                       table_key_equivalent_group, table_key_group_map, join_cond):
        """
            Get the join keys between two tables
        """

        actual_join_cond = []
        for cond in join_cond[left_table]:
            if cond in right_bound_factor.join_cond:
                actual_join_cond.append(cond)
        equivalent_key_group = dict()
        union_key_group_set = table_equivalent_group[left_table].union(right_bound_factor.equivalent_groups)
        union_key_group = dict()
        new_join_cond = right_bound_factor.join_cond.union(join_cond[left_table])
        if len(actual_join_cond) != 0:
            for cond in actual_join_cond:
                key1 = cond.split("=")[0].strip()
                key2 = cond.split("=")[1].strip()
                if key1.split(".")[0] == left_table:
                    key_left = tables_all[left_table] + "." + key1.split(".")[-1]
                    key_group = table_key_group_map[left_table][key_left]
                    if key_group not in equivalent_key_group:
                        equivalent_key_group[key_group] = dict()
                    if left_table in equivalent_key_group[key_group]:
                        equivalent_key_group[key_group]["left"].append(key_left)
                    else:
                        equivalent_key_group[key_group]["left"] = [key_left]
                    right_table = key2.split(".")[0]
                    key_right = tables_all[right_table] + "." + key2.split(".")[-1]
                    key_group_t = table_key_group_map[right_table][key_right]
                    assert key_group_t == key_group, f"key group mismatch for join {cond}"
                    if "right" in equivalent_key_group[key_group]:
                        equivalent_key_group[key_group]["right"].append(key_right)
                    else:
                        equivalent_key_group[key_group]["right"] = [key_right]
                else:
                    assert key2.split(".")[0] == left_table, f"unrecognized table alias"
                    key_left = tables_all[left_table] + "." + key2.split(".")[-1]
                    key_group = table_key_group_map[left_table][key_left]
                    if key_group not in equivalent_key_group:
                        equivalent_key_group[key_group] = dict()
                    if left_table in equivalent_key_group[key_group]:
                        equivalent_key_group[key_group]["left"].append(key_left)
                    else:
                        equivalent_key_group[key_group]["left"] = [key_left]
                    right_table = key1.split(".")[0]
                    key_right = tables_all[right_table] + "." + key1.split(".")[-1]
                    key_group_t = table_key_group_map[right_table][key_right]
                    assert key_group_t == key_group, f"key group mismatch for join {cond}"
                    if "right" in equivalent_key_group[key_group]:
                        equivalent_key_group[key_group]["right"].append(key_right)
                    else:
                        equivalent_key_group[key_group]["right"] = [key_right]

            for group in union_key_group_set:
                if group in equivalent_key_group:
                    new_left_key = []
                    for key in table_key_equivalent_group[left_table][group]:
                        if key not in equivalent_key_group[group]["left"]:
                            new_left_key.append(key)
                    if len(new_left_key) != 0:
                        union_key_group[group] = [("left", new_left_key)]
                    new_right_key = []
                    for key in right_bound_factor.table_key_equivalent_group[group]:
                        if key not in equivalent_key_group[group]["right"]:
                            new_right_key.append(key)
                    if len(new_right_key) != 0:
                        if group in union_key_group:
                            union_key_group[group].append(("right", new_right_key))
                        else:
                            union_key_group[group] = [("right", new_right_key)]
                else:
                    if group in table_key_equivalent_group[left_table]:
                        if group in union_key_group:
                            union_key_group[group].append(("left", table_key_equivalent_group[left_table][group]))
                        else:
                            union_key_group[group] = [("left", table_key_equivalent_group[left_table][group])]
                    if group in right_bound_factor.table_key_equivalent_group:
                        if group in union_key_group:
                            union_key_group[group].append(
                                ("right", right_bound_factor.table_key_equivalent_group[group]))
                        else:
                            union_key_group[group] = [("right", right_bound_factor.table_key_equivalent_group[group])]

        else:
            common_key_group = table_equivalent_group[left_table].intersection(right_bound_factor.equivalent_groups)
            common_key_group = list(common_key_group)[0]
            for group in union_key_group_set:
                if group == common_key_group:
                    equivalent_key_group[group] = dict()
                    equivalent_key_group[group]["left"] = table_key_equivalent_group[left_table][group]
                    equivalent_key_group[group]["right"] = right_bound_factor.table_key_equivalent_group[group]
                else:
                    if group in table_key_equivalent_group[left_table]:
                        if group in union_key_group:
                            union_key_group[group].append(("left", table_key_equivalent_group[left_table][group]))
                        else:
                            union_key_group[group] = [("left", table_key_equivalent_group[left_table][group])]
                    if group in right_bound_factor.table_key_equivalent_group:
                        if group in union_key_group:
                            union_key_group[group].append(
                                ("right", right_bound_factor.table_key_equivalent_group[group]))
                        else:
                            union_key_group[group] = [("right", right_bound_factor.table_key_equivalent_group[group])]

        return equivalent_key_group, union_key_group_set, union_key_group, new_join_cond

    def get_additional_join_with_table_group(self, left_table, right_union_key_group, table_equivalent_group,
                                             table_key_equivalent_group):
        common_key_group = table_equivalent_group[left_table].intersection(set(right_union_key_group.keys()))
        union_key_group_set = table_equivalent_group[left_table].union(set(right_union_key_group.keys()))
        union_key_group = copy.deepcopy(right_union_key_group)
        all_join_predicates = []
        for group in union_key_group_set:
            if group in common_key_group:
                left_key = table_key_equivalent_group[left_table][group][0]
                left_key = left_table + "." + left_key.split(".")[-1]
                right_key = right_union_key_group[group]
                join_predicate = left_key + " = " + right_key
                all_join_predicates.append(join_predicate)
            if group not in union_key_group:
                assert group in table_key_equivalent_group[left_table]
                left_key = table_key_equivalent_group[left_table][group][0]
                left_key = left_table + "." + left_key.split(".")[-1]
                union_key_group[group] = left_key

        return all_join_predicates, union_key_group

    def join_two_tables(self, sub_plan_query_str, left_table, right_table, tables_all, conditional_factors, join_keys,
                        table_equivalent_group, table_key_equivalent_group, table_key_group_map, join_cond):
        """
            Get the cardinality bound by joining the left_table with the right_table
            :param left_table:
            :param right_table:
        """
        equivalent_key_group, union_key_group_set, union_key_group, new_join_cond = \
            self.get_join_keys_two_tables(left_table, right_table, table_equivalent_group, table_key_equivalent_group,
                                          table_key_group_map, join_cond, join_keys, tables_all)
        cond_factor_left = conditional_factors[left_table]
        cond_factor_right = conditional_factors[right_table]
        bin_mode_left = self.table_buckets[tables_all[left_table]].oned_bin_modes
        bin_mode_right = self.table_buckets[tables_all[right_table]].oned_bin_modes
        key_group_pdf = dict()
        key_group_bin_mode = dict()
        new_union_key_group = dict()
        res = cond_factor_right.table_len
        new_na_values = dict()
        new_variables = dict()
        for key_group in equivalent_key_group:
            #if len(equivalent_key_group[key_group][left_table]) > 1:
             #   print(len(equivalent_key_group[key_group][left_table]), sub_plan_query_str)
            #if len(equivalent_key_group[key_group][right_table]) > 1:
             #   print(len(equivalent_key_group[key_group][right_table]), sub_plan_query_str)
            all_pdfs = [cond_factor_left.pdfs[key] * cond_factor_left.table_len * cond_factor_left.na_values[key]
                        for key in equivalent_key_group[key_group][left_table]] + \
                       [cond_factor_right.pdfs[key] * res * cond_factor_right.na_values[key]
                        for key in equivalent_key_group[key_group][right_table]]
            all_bin_modes = [bin_mode_left[key] for key in equivalent_key_group[key_group][left_table]] + \
                            [bin_mode_right[key] for key in equivalent_key_group[key_group][right_table]]
            for key in equivalent_key_group[key_group][left_table] + equivalent_key_group[key_group][right_table]:
                new_variables[key] = key_group
            new_pdf, new_bin_mode = self.compute_bound_oned(all_pdfs, all_bin_modes, return_factor=True)
            res = np.sum(new_pdf)
            if res == 0:
                res = 10.0
                new_pdf[-1] = 1
                key_group_pdf[key_group] = new_pdf
            else:
                key_group_pdf[key_group] = new_pdf / res
            key_group_bin_mode[key_group] = new_bin_mode
            new_union_key_group[key_group] = [key_group]
            new_na_values[key_group] = 1.0

        for group in union_key_group:
            if group not in new_union_key_group:
                new_union_key_group[group] = []
            for table, keys in union_key_group[group]:
                for key in keys:
                    new_union_key_group[group].append(key)
                    key_group_pdf[key] = conditional_factors[table].pdfs[key]
                    key_group_bin_mode[key] = self.table_buckets[tables_all[table]].oned_bin_modes[key]
                    new_na_values[key] = conditional_factors[table].na_values[key]

        new_factor = Group_Factor(sub_plan_query_str, res, new_variables, key_group_pdf, key_group_bin_mode,
                                  union_key_group_set, new_union_key_group, new_na_values, new_join_cond)
        return new_factor, res

    def get_join_keys_two_tables(self, left_table, right_table, table_equivalent_group, table_key_equivalent_group,
                                 table_key_group_map, join_cond, join_keys, tables_all):
        """
            Get the join keys between two tables
        """
        actual_join_cond = []
        for cond in join_cond[left_table]:
            if cond in join_cond[right_table]:
                actual_join_cond.append(cond)
        equivalent_key_group = dict()
        union_key_group_set = table_equivalent_group[left_table].union(table_equivalent_group[right_table])
        union_key_group = dict()
        new_join_cond = join_cond[left_table].union(join_cond[right_table])
        if len(actual_join_cond) != 0:
            for cond in actual_join_cond:
                key1 = cond.split("=")[0].strip()
                key2 = cond.split("=")[1].strip()
                if key1.split(".")[0] == left_table:
                    key_left = tables_all[left_table] + "." + key1.split(".")[-1]
                    key_group = table_key_group_map[left_table][key_left]
                    if key_group not in equivalent_key_group:
                        equivalent_key_group[key_group] = dict()
                    if left_table in equivalent_key_group[key_group]:
                        equivalent_key_group[key_group][left_table].append(key_left)
                    else:
                        equivalent_key_group[key_group][left_table] = [key_left]
                    assert key2.split(".")[0] == right_table, f"unrecognized table alias"
                    key_right = tables_all[right_table] + "." + key2.split(".")[-1]
                    key_group_t = table_key_group_map[right_table][key_right]
                    assert key_group_t == key_group, f"key group mismatch for join {cond}"
                    if right_table in equivalent_key_group[key_group]:
                        equivalent_key_group[key_group][right_table].append(key_right)
                    else:
                        equivalent_key_group[key_group][right_table] = [key_right]
                else:
                    assert key2.split(".")[0] == left_table, f"unrecognized table alias"
                    key_left = tables_all[left_table] + "." + key2.split(".")[-1]
                    key_group = table_key_group_map[left_table][key_left]
                    if key_group not in equivalent_key_group:
                        equivalent_key_group[key_group] = dict()
                    if left_table in equivalent_key_group[key_group]:
                        equivalent_key_group[key_group][left_table].append(key_left)
                    else:
                        equivalent_key_group[key_group][left_table] = [key_left]
                    assert key1.split(".")[0] == right_table, f"unrecognized table alias"
                    key_right = tables_all[right_table] + "." + key1.split(".")[-1]
                    key_group_t = table_key_group_map[right_table][key_right]
                    assert key_group_t == key_group, f"key group mismatch for join {cond}"
                    if right_table in equivalent_key_group[key_group]:
                        equivalent_key_group[key_group][right_table].append(key_right)
                    else:
                        equivalent_key_group[key_group][right_table] = [key_right]

            for group in union_key_group_set:
                if group in equivalent_key_group:
                    new_left_key = []
                    for key in table_key_equivalent_group[left_table][group]:
                        if key not in equivalent_key_group[group][left_table]:
                            new_left_key.append(key)
                    if len(new_left_key) != 0:
                        union_key_group[group] = [(left_table, new_left_key)]
                    new_right_key = []
                    for key in table_key_equivalent_group[right_table][group]:
                        if key not in equivalent_key_group[group][right_table]:
                            new_right_key.append(key)
                    if len(new_right_key) != 0:
                        if group in union_key_group:
                            union_key_group[group].append((right_table, new_right_key))
                        else:
                            union_key_group[group] = [(right_table, new_right_key)]
                else:
                    if group in table_key_equivalent_group[left_table]:
                        if group in union_key_group:
                            union_key_group[group].append((left_table, table_key_equivalent_group[left_table][group]))
                        else:
                            union_key_group[group] = [(left_table, table_key_equivalent_group[left_table][group])]
                    if group in table_key_equivalent_group[right_table]:
                        if group in union_key_group:
                            union_key_group[group].append((right_table, table_key_equivalent_group[right_table][group]))
                        else:
                            union_key_group[group] = [(right_table, table_key_equivalent_group[right_table][group])]

        else:
            common_key_group = table_equivalent_group[left_table].intersection(table_equivalent_group[right_table])
            common_key_group = list(common_key_group)[0]
            for group in union_key_group_set:
                if group == common_key_group:
                    equivalent_key_group[group] = dict()
                    equivalent_key_group[group][left_table] = table_key_equivalent_group[left_table][group]
                    equivalent_key_group[group][right_table] = table_key_equivalent_group[right_table][group]
                elif group in table_key_equivalent_group[left_table]:
                    if group in union_key_group:
                        union_key_group[group].append((left_table, table_key_equivalent_group[left_table][group]))
                    else:
                        union_key_group[group] = [(left_table, table_key_equivalent_group[left_table][group])]
                else:
                    if group in union_key_group:
                        union_key_group[group].append((right_table, table_key_equivalent_group[right_table][group]))
                    else:
                        union_key_group[group] = [(right_table, table_key_equivalent_group[right_table][group])]

        return equivalent_key_group, union_key_group_set, union_key_group, new_join_cond

    def get_additional_joins_two_tables(self, left_table, right_table, table_equivalent_group,
                                        table_key_equivalent_group):
        common_key_group = table_equivalent_group[left_table].intersection(table_equivalent_group[right_table])
        union_key_group_set = table_equivalent_group[left_table].union(table_equivalent_group[right_table])
        union_key_group = dict()
        all_join_predicates = []
        for group in union_key_group_set:
            if group in common_key_group:
                left_key = table_key_equivalent_group[left_table][group][0]
                left_key = left_table + "." + left_key.split(".")[-1]
                right_key = table_key_equivalent_group[right_table][group][0]
                right_key = right_table + "." + right_key.split(".")[-1]
                join_predicate = left_key + " = " + right_key
                all_join_predicates.append(join_predicate)
            if group in table_key_equivalent_group[left_table]:
                left_key = table_key_equivalent_group[left_table][group][0]
                left_key = left_table + "." + left_key.split(".")[-1]
                union_key_group[group] = left_key
            else:
                right_key = table_key_equivalent_group[right_table][group][0]
                right_key = right_table + "." + right_key.split(".")[-1]
                union_key_group[group] = right_key

        return all_join_predicates, union_key_group

    def get_sub_plan_join_key(self, sub_plan_query, join_cond):
        # returning a subset of join_keys covered by the tables in sub_plan_query
        touched_join_cond = set()
        untouched_join_cond = set()
        for tab in join_cond:
            if tab in sub_plan_query:
                touched_join_cond = touched_join_cond.union(join_cond[tab])
            else:
                untouched_join_cond = untouched_join_cond.union(join_cond[tab])
        touched_join_cond -= untouched_join_cond

        join_keys = dict()
        for cond in touched_join_cond:
            key1 = cond.split("=")[0].strip()
            table1 = key1.split(".")[0].strip()
            if table1 not in join_keys:
                join_keys[table1] = set([key1])
            else:
                join_keys[table1].add(key1)

            key2 = cond.split("=")[1].strip()
            table2 = key2.split(".")[0].strip()
            if table2 not in join_keys:
                join_keys[table2] = set([key2])
            else:
                join_keys[table2].add(key2)

        return join_keys
