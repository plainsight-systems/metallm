#include <algorithm>
#include <compare>
#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "core/bytes.hpp"
#include "core/errors.hpp"
#include "core/files.hpp"
#include "core/json.hpp"
#include "core/sha256.hpp"
#include "metallm/runtime/execution_plan.hpp"
#include "models/store/store_internal.hpp"
#include "runtime/planning/planning_internal.hpp"

namespace metallm::runtime {

using internal::fail;
using internal::JsonLimits;
using internal::JsonValue;

namespace {

constexpr Stage kStage = Stage::kPlanning;
constexpr std::uint32_t kGraphFormatVersion = 3;
constexpr std::uint64_t kMaxGraphJsonBytes = 64U << 20U;
constexpr std::uint64_t kMaxGraphIndexJsonBytes = 64U << 10U;

struct BindingStageClassification {
  int stage_bucket = 1;  // 0 = pre-layer, 1 = layer, 2 = post-layer.
  int sub_rank = 60;
  GraphOpKind kind = GraphOpKind::kCustom;
  std::string_view suffix = "custom";
};

BindingStageClassification classify_binding_stage(
    const models::TensorBinding& binding, const models::ResolvedModel& model) {
  using models::TensorRole;
  switch (binding.role) {
    case TensorRole::kTokenEmbedding:
      return {.stage_bucket = 0,
              .sub_rank = 0,
              .kind = GraphOpKind::kTokenEmbedding,
              .suffix = "token_embedding"};

    // Pre-attention hyper-connection & norm.
    case TensorRole::kAttentionHcNorm:
    case TensorRole::kAttentionHcInputMixDown:
    case TensorRole::kAttentionHcInputMixUp:
      return {.stage_bucket = 1,
              .sub_rank = 10,
              .kind = GraphOpKind::kHyperConnection,
              .suffix = "attention_hc_pre"};
    case TensorRole::kAttentionNorm:
      return {.stage_bucket = 1,
              .sub_rank = 20,
              .kind = GraphOpKind::kNorm,
              .suffix = "attention_norm"};

    // Attention / linear attention mixers.
    case TensorRole::kQueryProjection:
    case TensorRole::kQueryOutputGateProjection:
    case TensorRole::kKeyProjection:
    case TensorRole::kValueProjection:
    case TensorRole::kOutputProjection:
    case TensorRole::kQueryNorm:
    case TensorRole::kKeyNorm:
    case TensorRole::kIndexerQueryKeyProjection:
    case TensorRole::kIndexerQueryNorm:
    case TensorRole::kIndexerKeyNorm:
      return {.stage_bucket = 1,
              .sub_rank = 30,
              .kind = GraphOpKind::kAttention,
              .suffix = "attention"};
    case TensorRole::kLinearAttentionQkvProjection:
    case TensorRole::kLinearAttentionZProjection:
    case TensorRole::kLinearAttentionAProjection:
    case TensorRole::kLinearAttentionBProjection:
    case TensorRole::kLinearAttentionConvWeight:
    case TensorRole::kLinearAttentionALog:
    case TensorRole::kLinearAttentionDtBias:
    case TensorRole::kLinearAttentionNorm:
    case TensorRole::kLinearAttentionOutputProjection:
      return {.stage_bucket = 1,
              .sub_rank = 30,
              .kind = GraphOpKind::kLinearAttention,
              .suffix = "linear_attention"};

    // Post-attention norm & hyper-connection inject.
    case TensorRole::kPostAttentionNorm:
      return {.stage_bucket = 1,
              .sub_rank = 40,
              .kind = GraphOpKind::kNorm,
              .suffix = "post_attention_norm"};
    case TensorRole::kAttentionHcBlockInject:
      return {.stage_bucket = 1,
              .sub_rank = 45,
              .kind = GraphOpKind::kHyperConnection,
              .suffix = "attention_hc_inject"};

    // Pre-FFN hyper-connection & norms (strictly after attention/post-attn).
    case TensorRole::kMlpHcNorm:
    case TensorRole::kMlpHcInputMixDown:
    case TensorRole::kMlpHcInputMixUp:
      return {.stage_bucket = 1,
              .sub_rank = 50,
              .kind = GraphOpKind::kHyperConnection,
              .suffix = "mlp_hc_pre"};
    case TensorRole::kFeedForwardNorm:
      return {.stage_bucket = 1,
              .sub_rank = 60,
              .kind = GraphOpKind::kNorm,
              .suffix = "feed_forward_norm"};
    case TensorRole::kRoutedFeedForwardPreNorm:
      return {.stage_bucket = 1,
              .sub_rank = 61,
              .kind = GraphOpKind::kNorm,
              .suffix = "routed_feed_forward_pre_norm"};

    // Dense & MoE feed-forward blocks.
    case TensorRole::kGateProjection:
    case TensorRole::kUpProjection:
    case TensorRole::kDownProjection:
      return {.stage_bucket = 1,
              .sub_rank = 70,
              .kind = GraphOpKind::kFeedForward,
              .suffix = "feed_forward"};
    case TensorRole::kMoeRouterWeight:
    case TensorRole::kMoeRouterScale:
    case TensorRole::kMoeRouterPerExpertScale:
    case TensorRole::kMoeExpertsGateUpProjection:
    case TensorRole::kMoeExpertsDownProjection:
    case TensorRole::kSharedExpertGateProjection:
    case TensorRole::kSharedExpertUpProjection:
    case TensorRole::kSharedExpertDownProjection:
    case TensorRole::kSharedExpertGateWeight:
      return {.stage_bucket = 1,
              .sub_rank = 75,
              .kind = GraphOpKind::kMixtureOfExperts,
              .suffix = "mixture_of_experts"};

    // Post-FFN norms, layer scalar & hyper-connection inject.
    case TensorRole::kPostFeedForwardNorm:
      return {.stage_bucket = 1,
              .sub_rank = 80,
              .kind = GraphOpKind::kNorm,
              .suffix = "post_feed_forward_norm"};
    case TensorRole::kSharedFeedForwardPostNorm:
      return {.stage_bucket = 1,
              .sub_rank = 81,
              .kind = GraphOpKind::kNorm,
              .suffix = "shared_feed_forward_post_norm"};
    case TensorRole::kRoutedFeedForwardPostNorm:
      return {.stage_bucket = 1,
              .sub_rank = 82,
              .kind = GraphOpKind::kNorm,
              .suffix = "routed_feed_forward_post_norm"};
    case TensorRole::kLayerScalar:
      return {.stage_bucket = 1,
              .sub_rank = 85,
              .kind = GraphOpKind::kNorm,
              .suffix = "layer_scalar"};
    case TensorRole::kMlpHcBlockInject:
      return {.stage_bucket = 1,
              .sub_rank = 88,
              .kind = GraphOpKind::kHyperConnection,
              .suffix = "mlp_hc_inject"};

    // Per-layer embedding & auxiliary n-gram lookup tables.
    case TensorRole::kPleNgramHeadOffsets:
    case TensorRole::kPleNgramHeadVocabSizes:
    case TensorRole::kPleNgramEmbeddingShard:
    case TensorRole::kPleKeyProjection:
    case TensorRole::kPleValueProjection:
    case TensorRole::kPleKeyNorm:
    case TensorRole::kPleQueryNorm:
    case TensorRole::kPleConvNorm:
    case TensorRole::kPleConvWeight:
    case TensorRole::kPleLayerMultipliers:
      return {.stage_bucket = binding.layer.has_value() ? 1 : 0,
              .sub_rank = binding.layer.has_value() ? 90 : 10,
              .kind = GraphOpKind::kPerLayerEmbedding,
              .suffix = binding.layer.has_value() ? "per_layer_embedding"
                                                  : "ple_table_lookup"};

    // Post-layer output hyper-connection, output norm, output head.
    case TensorRole::kOutputHcNorm:
    case TensorRole::kOutputHcInputMixDown:
    case TensorRole::kOutputHcInputMixUp:
      return {.stage_bucket = 2,
              .sub_rank = 10,
              .kind = GraphOpKind::kHyperConnection,
              .suffix = "output_hc"};
    case TensorRole::kOutputNorm:
      return {.stage_bucket = 2,
              .sub_rank = 20,
              .kind = GraphOpKind::kNorm,
              .suffix = "output_norm"};
    case TensorRole::kOutputHead:
      return {.stage_bucket = 2,
              .sub_rank = 30,
              .kind = GraphOpKind::kOutputProjection,
              .suffix = "output_projection"};
  }
  if (binding.layer.has_value() && *binding.layer < model.layers.size()) {
    const models::LayerSpec& layer = model.layers[*binding.layer];
    if (std::holds_alternative<models::GatedDeltaNetMixerSpec>(layer.mixer)) {
      return {.stage_bucket = 1,
              .sub_rank = 30,
              .kind = GraphOpKind::kLinearAttention,
              .suffix = "linear_attention"};
    }
    if (std::holds_alternative<models::MoeSpec>(layer.feed_forward)) {
      return {.stage_bucket = 1,
              .sub_rank = 75,
              .kind = GraphOpKind::kMixtureOfExperts,
              .suffix = "mixture_of_experts"};
    }
  }
  return {.stage_bucket = binding.layer.has_value() ? 1 : 2,
          .sub_rank = 95,
          .kind = GraphOpKind::kCustom,
          .suffix = "custom"};
}

std::filesystem::path graph_index_path(
    const models::ModelStore& store, const models::ArtifactId& artifact_id,
    const models::ModelSelection& selection) {
  return store.state()->derived / "graphs" / "index" /
         (artifact_id.hex + "_" +
          planning_internal::selection_storage_key(selection) + ".json");
}

std::string serialize_graph_index(const LogicalGraph& graph) {
  return internal::write_json(JsonValue::make_object({
      {"format_version", JsonValue::make_unsigned(graph.format_version)},
      {"graph_id", JsonValue::make_string(graph.graph_id)},
      {"artifact_id", JsonValue::make_string(graph.artifact_id.hex)},
      {"family", JsonValue::make_string(graph.family)},
  }));
}

std::optional<std::string> try_read_indexed_graph_id(
    const std::filesystem::path& index_path,
    const models::ResolvedModel& model) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(index_path, ec) || ec) {
    return std::nullopt;
  }
  auto text = internal::read_file(index_path, kMaxGraphIndexJsonBytes, kStage);
  if (!text) {
    return std::nullopt;
  }
  auto parsed = internal::parse_json(
      *text, JsonLimits{.max_bytes = kMaxGraphIndexJsonBytes}, kStage,
      index_path.string());
  if (!parsed || !parsed->is_object()) {
    return std::nullopt;
  }
  const JsonValue* ver = parsed->find("format_version");
  const JsonValue* gid = parsed->find("graph_id");
  const JsonValue* aid = parsed->find("artifact_id");
  const JsonValue* fam = parsed->find("family");
  if (ver == nullptr || !ver->as_uint64() ||
      *ver->as_uint64() != kGraphFormatVersion || gid == nullptr ||
      gid->as_string() == nullptr || gid->as_string()->empty() ||
      aid == nullptr || aid->as_string() == nullptr ||
      *aid->as_string() != model.artifact.manifest.id.hex || fam == nullptr ||
      fam->as_string() == nullptr || *fam->as_string() != model.family) {
    return std::nullopt;
  }
  return *gid->as_string();
}

JsonValue serialize_graph_body(const LogicalGraph& graph) {
  std::vector<JsonValue> extra_components;
  extra_components.reserve(graph.selection.extra_components.size());
  for (const models::ComponentKind comp : graph.selection.extra_components) {
    extra_components.push_back(
        JsonValue::make_unsigned(static_cast<std::uint64_t>(comp)));
  }

  std::vector<JsonValue> views_json;
  views_json.reserve(graph.tensor_views.size());
  for (const GraphTensorView& view : graph.tensor_views) {
    std::vector<JsonValue> shape_json;
    shape_json.reserve(view.shape.size());
    for (const std::uint64_t dim : view.shape) {
      shape_json.push_back(JsonValue::make_unsigned(dim));
    }
    std::vector<JsonValue::Member> members = {
        {"binding_index", JsonValue::make_unsigned(view.binding_index)},
        {"tensor_index", JsonValue::make_unsigned(view.tensor_index)},
        {"file_index", JsonValue::make_unsigned(view.file_index)},
        {"byte_offset", JsonValue::make_unsigned(view.byte_offset)},
        {"byte_length", JsonValue::make_unsigned(view.byte_length)},
        {"encoding",
         JsonValue::make_unsigned(static_cast<std::uint64_t>(view.encoding))},
        {"shape", JsonValue::make_array(std::move(shape_json))},
    };
    if (const auto& aux = view.auxiliary_name) {
      members.emplace_back("auxiliary_name", JsonValue::make_string(*aux));
    }
    views_json.push_back(JsonValue::make_object(std::move(members)));
  }

  std::vector<JsonValue> states_json;
  states_json.reserve(graph.state_owners.size());
  for (const GraphStateOwner& st : graph.state_owners) {
    std::vector<JsonValue::Member> members = {
        {"state_id", JsonValue::make_unsigned(st.state_id)},
        {"owner_id", JsonValue::make_unsigned(st.owner_id)},
        {"layer", JsonValue::make_unsigned(st.layer)},
        {"role", JsonValue::make_unsigned(static_cast<std::uint64_t>(st.role))},
    };
    if (st.alias_of_state_id.has_value()) {
      members.emplace_back("alias_of_state_id",
                           JsonValue::make_unsigned(*st.alias_of_state_id));
    }
    states_json.push_back(JsonValue::make_object(std::move(members)));
  }

  std::vector<JsonValue> ops_json;
  ops_json.reserve(graph.ops.size());
  for (const GraphOp& op : graph.ops) {
    std::vector<JsonValue> weights_json;
    weights_json.reserve(op.weight_bindings.size());
    for (const std::uint32_t w : op.weight_bindings) {
      weights_json.push_back(JsonValue::make_unsigned(w));
    }
    std::vector<JsonValue> st_ids_json;
    st_ids_json.reserve(op.state_ids.size());
    for (const std::uint32_t s : op.state_ids) {
      st_ids_json.push_back(JsonValue::make_unsigned(s));
    }
    std::vector<JsonValue> deps_json;
    deps_json.reserve(op.dependencies.size());
    for (const std::uint32_t d : op.dependencies) {
      deps_json.push_back(JsonValue::make_unsigned(d));
    }
    std::vector<JsonValue::Member> members = {
        {"id", JsonValue::make_unsigned(op.id)},
        {"kind", JsonValue::make_unsigned(static_cast<std::uint64_t>(op.kind))},
        {"name", JsonValue::make_string(op.name)},
        {"weight_bindings", JsonValue::make_array(std::move(weights_json))},
        {"state_ids", JsonValue::make_array(std::move(st_ids_json))},
        {"dependencies", JsonValue::make_array(std::move(deps_json))},
    };
    if (const auto layer_val = op.layer) {
      members.emplace_back("layer", JsonValue::make_unsigned(*layer_val));
    }
    ops_json.push_back(JsonValue::make_object(std::move(members)));
  }

  return JsonValue::make_object({
      {"format_version", JsonValue::make_unsigned(graph.format_version)},
      {"artifact_id", JsonValue::make_string(graph.artifact_id.hex)},
      {"entry_point", JsonValue::make_unsigned(static_cast<std::uint64_t>(
                          graph.selection.entry_point))},
      {"extra_components", JsonValue::make_array(std::move(extra_components))},
      {"family", JsonValue::make_string(graph.family)},
      {"tensor_views", JsonValue::make_array(std::move(views_json))},
      {"state_owners", JsonValue::make_array(std::move(states_json))},
      {"ops", JsonValue::make_array(std::move(ops_json))},
  });
}

std::string serialize_graph(const LogicalGraph& graph) {
  JsonValue body = serialize_graph_body(graph);
  body.members.emplace_back("graph_id", JsonValue::make_string(graph.graph_id));
  return internal::write_json(body);
}

Result<LogicalGraph> parse_graph(std::string_view text,
                                 std::string_view file_label) {
  auto parsed = internal::parse_json(
      text, JsonLimits{.max_bytes = kMaxGraphJsonBytes}, kStage, file_label);
  if (!parsed) {
    return std::unexpected(parsed.error());
  }
  if (!parsed->is_object()) {
    return fail(kStage, ErrorCode::kMalformed,
                "graph record is not a JSON object", std::string(file_label));
  }
  const auto req_u64 = [&](const JsonValue& obj,
                           std::string_view key) -> Result<std::uint64_t> {
    const JsonValue* v = obj.find(key);
    if (v == nullptr || !v->as_uint64()) {
      return fail(kStage, ErrorCode::kMalformed,
                  "graph record missing unsigned field: " + std::string(key),
                  std::string(file_label));
    }
    return *v->as_uint64();
  };
  const auto req_str = [&](const JsonValue& obj,
                           std::string_view key) -> Result<std::string> {
    const JsonValue* v = obj.find(key);
    if (v == nullptr || v->as_string() == nullptr) {
      return fail(kStage, ErrorCode::kMalformed,
                  "graph record missing string field: " + std::string(key),
                  std::string(file_label));
    }
    return *v->as_string();
  };

  auto version = req_u64(*parsed, "format_version");
  if (!version) {
    return std::unexpected(version.error());
  }
  if (*version != kGraphFormatVersion) {
    return fail(kStage, ErrorCode::kUnsupported,
                "unsupported persisted graph format version",
                std::string(file_label));
  }
  auto graph_id = req_str(*parsed, "graph_id");
  auto artifact_id = req_str(*parsed, "artifact_id");
  auto entry_point = req_u64(*parsed, "entry_point");
  auto family = req_str(*parsed, "family");
  if (!graph_id || !artifact_id || !entry_point || !family) {
    return fail(kStage, ErrorCode::kMalformed, "graph record header is corrupt",
                std::string(file_label));
  }

  LogicalGraph graph;
  graph.format_version = static_cast<std::uint32_t>(*version);
  graph.graph_id = std::move(*graph_id);
  graph.artifact_id.hex = std::move(*artifact_id);
  graph.selection.entry_point = static_cast<models::EntryPoint>(*entry_point);
  graph.family = std::move(*family);

  if (const JsonValue* extras = parsed->find("extra_components");
      extras != nullptr && extras->is_array()) {
    for (const JsonValue& item : extras->items) {
      auto val = item.as_uint64();
      if (!val) {
        return fail(kStage, ErrorCode::kMalformed, "invalid extra_components",
                    std::string(file_label));
      }
      graph.selection.extra_components.push_back(
          static_cast<models::ComponentKind>(*val));
    }
  }

  const JsonValue* views = parsed->find("tensor_views");
  const JsonValue* states = parsed->find("state_owners");
  const JsonValue* ops = parsed->find("ops");
  if (views == nullptr || !views->is_array() || states == nullptr ||
      !states->is_array() || ops == nullptr || !ops->is_array()) {
    return fail(kStage, ErrorCode::kMalformed,
                "graph record missing required arrays",
                std::string(file_label));
  }

  graph.tensor_views.reserve(views->items.size());
  for (const JsonValue& item : views->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "invalid tensor view entry",
                  std::string(file_label));
    }
    auto binding_idx = req_u64(item, "binding_index");
    auto tensor_idx = req_u64(item, "tensor_index");
    auto file_idx = req_u64(item, "file_index");
    auto byte_offset = req_u64(item, "byte_offset");
    auto byte_length = req_u64(item, "byte_length");
    auto enc = req_u64(item, "encoding");
    if (!binding_idx || !tensor_idx || !file_idx || !byte_offset ||
        !byte_length || !enc) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt tensor view fields",
                  std::string(file_label));
    }
    GraphTensorView view;
    view.binding_index = static_cast<std::uint32_t>(*binding_idx);
    view.tensor_index = static_cast<std::uint32_t>(*tensor_idx);
    view.file_index = static_cast<std::uint32_t>(*file_idx);
    view.byte_offset = *byte_offset;
    view.byte_length = *byte_length;
    view.encoding = static_cast<Encoding>(*enc);
    if (const JsonValue* aux = item.find("auxiliary_name");
        aux != nullptr && aux->as_string() != nullptr) {
      view.auxiliary_name = *aux->as_string();
    }
    if (const JsonValue* shape = item.find("shape");
        shape != nullptr && shape->is_array()) {
      view.shape.reserve(shape->items.size());
      for (const JsonValue& d : shape->items) {
        auto dim = d.as_uint64();
        if (!dim) {
          return fail(kStage, ErrorCode::kMalformed,
                      "corrupt tensor view shape", std::string(file_label));
        }
        view.shape.push_back(*dim);
      }
    }
    graph.tensor_views.push_back(std::move(view));
  }

  graph.state_owners.reserve(states->items.size());
  for (const JsonValue& item : states->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "invalid state owner entry",
                  std::string(file_label));
    }
    auto sid = req_u64(item, "state_id");
    auto oid = req_u64(item, "owner_id");
    auto layer = req_u64(item, "layer");
    auto role = req_u64(item, "role");
    if (!sid || !oid || !layer || !role) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt state owner fields",
                  std::string(file_label));
    }
    GraphStateOwner owner;
    owner.state_id = static_cast<std::uint32_t>(*sid);
    owner.owner_id = static_cast<std::uint32_t>(*oid);
    owner.layer = static_cast<std::uint32_t>(*layer);
    owner.role = static_cast<models::StateRole>(*role);
    if (const JsonValue* alias = item.find("alias_of_state_id");
        alias != nullptr) {
      if (const auto a_val = alias->as_uint64()) {
        owner.alias_of_state_id = static_cast<std::uint32_t>(*a_val);
      }
    }
    graph.state_owners.push_back(owner);
  }

  graph.ops.reserve(ops->items.size());
  for (const JsonValue& item : ops->items) {
    if (!item.is_object()) {
      return fail(kStage, ErrorCode::kMalformed, "invalid graph op entry",
                  std::string(file_label));
    }
    auto id = req_u64(item, "id");
    auto kind = req_u64(item, "kind");
    auto name = req_str(item, "name");
    if (!id || !kind || !name) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt graph op fields",
                  std::string(file_label));
    }
    GraphOp op;
    op.id = static_cast<std::uint32_t>(*id);
    op.kind = static_cast<GraphOpKind>(*kind);
    op.name = std::move(*name);
    if (const JsonValue* layer = item.find("layer"); layer != nullptr) {
      if (const auto l_val = layer->as_uint64()) {
        op.layer = static_cast<std::uint32_t>(*l_val);
      }
    }
    const auto read_u32_vec = [&](std::string_view key,
                                  std::vector<std::uint32_t>& out) -> bool {
      const JsonValue* arr = item.find(key);
      if (arr == nullptr || !arr->is_array()) {
        return false;
      }
      out.reserve(arr->items.size());
      for (const JsonValue& el : arr->items) {
        auto v = el.as_uint64();
        if (!v) {
          return false;
        }
        out.push_back(static_cast<std::uint32_t>(*v));
      }
      return true;
    };
    if (!read_u32_vec("weight_bindings", op.weight_bindings) ||
        !read_u32_vec("state_ids", op.state_ids) ||
        !read_u32_vec("dependencies", op.dependencies)) {
      return fail(kStage, ErrorCode::kMalformed, "corrupt graph op lists",
                  std::string(file_label));
    }
    graph.ops.push_back(std::move(op));
  }

  const std::string recomputed_id = internal::to_hex(internal::sha256(
      internal::as_bytes(internal::write_json(serialize_graph_body(graph)))));
  if (recomputed_id != graph.graph_id) {
    return fail(kStage, ErrorCode::kIntegrity,
                "persisted logical graph digest mismatch",
                std::string(file_label));
  }
  return graph;
}

}  // namespace

Result<LogicalGraph> compile_logical_graph(const models::ResolvedModel& model) {
  if (!model.artifact.tensors) {
    return fail(kStage, ErrorCode::kInvalidArgument,
                "cannot compile logical graph without tensor set");
  }
  const models::TensorSet& set = *model.artifact.tensors;

  LogicalGraph graph;
  graph.format_version = kGraphFormatVersion;
  graph.artifact_id = model.artifact.manifest.id;
  graph.selection = model.selection;
  graph.family = model.family;

  // 1. Record every primary and auxiliary tensor view.
  for (std::uint32_t b = 0; b < model.bindings.size(); ++b) {
    const models::TensorBinding& binding = model.bindings[b];
    auto loc = planning_internal::locate_tensor_slice(
        model,
        planning_internal::TensorSliceRef{
            .tensor = binding.tensor, .byte_offset = 0, .byte_length = 0},
        kStage);
    if (!loc) {
      return std::unexpected(loc.error());
    }
    const TensorDescriptor& desc = set.tensors[binding.tensor];
    graph.tensor_views.push_back(GraphTensorView{
        .binding_index = b,
        .auxiliary_name = std::nullopt,
        .tensor_index = binding.tensor,
        .file_index = loc->file_index,
        .byte_offset = loc->start,
        .byte_length = loc->length,
        .encoding = desc.encoding,
        .shape = desc.dims,
    });
    for (const models::AuxiliaryTensorRef& aux : binding.auxiliaries) {
      auto aux_loc = planning_internal::locate_tensor_slice(
          model,
          planning_internal::TensorSliceRef{
              .tensor = aux.tensor, .byte_offset = 0, .byte_length = 0},
          kStage);
      if (!aux_loc) {
        return std::unexpected(aux_loc.error());
      }
      const TensorDescriptor& aux_desc = set.tensors[aux.tensor];
      graph.tensor_views.push_back(GraphTensorView{
          .binding_index = b,
          .auxiliary_name = aux.name,
          .tensor_index = aux.tensor,
          .file_index = aux_loc->file_index,
          .byte_offset = aux_loc->start,
          .byte_length = aux_loc->length,
          .encoding = aux_desc.encoding,
          .shape = aux_desc.dims,
      });
    }
  }

  // 2. Resolve physical state owners (following alias_of_state to root owner).
  std::map<std::uint32_t, const models::StateSpec*> state_by_id;
  for (const models::StateSpec& st : model.state) {
    state_by_id[st.id] = &st;
  }
  for (const models::StateSpec& st : model.state) {
    std::uint32_t owner_id = st.id;
    std::optional<std::uint32_t> cur = st.alias_of_state;
    std::size_t hops = 0;
    while (cur.has_value()) {
      if (++hops > model.state.size()) {
        return fail(
            kStage, ErrorCode::kInvalidArgument,
            "cyclic state alias detected while compiling logical graph");
      }
      const auto it = state_by_id.find(*cur);
      if (it == state_by_id.end()) {
        return fail(kStage, ErrorCode::kInvalidArgument,
                    "state alias references unknown state id");
      }
      owner_id = it->second->id;
      cur = it->second->alias_of_state;
    }
    graph.state_owners.push_back(GraphStateOwner{
        .state_id = st.id,
        .owner_id = owner_id,
        .alias_of_state_id = st.alias_of_state,
        .layer = st.layer,
        .role = st.role,
    });
  }

  // 3. Group bindings into distinct, causally ordered sublayer ops by
  // (stage_bucket, layer, sub_rank, kind, suffix). Pre-attention, post-
  // attention, pre-FFN, and post-FFN norms stay in separate ops preserving
  // their exact execution order and dependencies.
  struct OpBucketKey {
    int stage_bucket = 1;
    std::uint32_t layer = 0;
    int sub_rank = 0;
    GraphOpKind kind = GraphOpKind::kCustom;
    std::string suffix;
    bool operator<(const OpBucketKey& other) const noexcept {
      return std::tie(stage_bucket, layer, sub_rank, kind, suffix) <
             std::tie(other.stage_bucket, other.layer, other.sub_rank,
                      other.kind, other.suffix);
    }
  };

  std::map<OpBucketKey, std::vector<std::uint32_t>> grouped_bindings;
  for (std::uint32_t b = 0; b < model.bindings.size(); ++b) {
    const models::TensorBinding& binding = model.bindings[b];
    const BindingStageClassification stage =
        classify_binding_stage(binding, model);
    OpBucketKey key;
    key.stage_bucket = stage.stage_bucket;
    key.layer = (stage.stage_bucket == 1 && binding.layer.has_value())
                    ? *binding.layer
                    : 0;
    key.sub_rank = stage.sub_rank;
    key.kind = stage.kind;
    key.suffix = std::string(stage.suffix);
    grouped_bindings[key].push_back(b);
  }

  // Emit explicit residual-add ops for StandardResidualSpec layers so the
  // logical graph preserves skip-connection dependencies around both the mixer
  // and feed-forward branches (distinct from Qwen4 HyperConnection ops).
  for (std::uint32_t l = 0; l < model.layers.size(); ++l) {
    if (!std::holds_alternative<models::StandardResidualSpec>(
            model.layers[l].residual)) {
      continue;
    }
    bool has_mixer = false;
    bool has_ffn = false;
    for (const auto& [k, _] : grouped_bindings) {
      if (k.stage_bucket != 1 || k.layer != l) {
        continue;
      }
      if (k.kind == GraphOpKind::kAttention ||
          k.kind == GraphOpKind::kLinearAttention) {
        has_mixer = true;
      } else if (k.kind == GraphOpKind::kFeedForward ||
                 k.kind == GraphOpKind::kMixtureOfExperts) {
        has_ffn = true;
      }
    }
    if (has_mixer) {
      grouped_bindings[OpBucketKey{
          .stage_bucket = 1,
          .layer = l,
          .sub_rank = 48,
          .kind = GraphOpKind::kResidualAdd,
          .suffix = "attention_residual_add",
      }] = {};
    }
    if (has_ffn) {
      grouped_bindings[OpBucketKey{
          .stage_bucket = 1,
          .layer = l,
          .sub_rank = 84,
          .kind = GraphOpKind::kResidualAdd,
          .suffix = "feed_forward_residual_add",
      }] = {};
    }
  }

  // Partition states per layer into mixer states vs PLE states so each op
  // declares only the state IDs it actually reads/writes.
  std::map<std::uint32_t, std::vector<std::uint32_t>> mixer_states_by_layer;
  std::map<std::uint32_t, std::vector<std::uint32_t>> ple_states_by_layer;
  for (const models::StateSpec& st : model.state) {
    const bool layer_is_deltanet =
        st.layer < model.layers.size() &&
        std::holds_alternative<models::GatedDeltaNetMixerSpec>(
            model.layers[st.layer].mixer);
    if (st.role == models::StateRole::kNgramTokenHistory ||
        (st.role == models::StateRole::kConvolutionHistory &&
         !layer_is_deltanet)) {
      ple_states_by_layer[st.layer].push_back(st.id);
    } else {
      mixer_states_by_layer[st.layer].push_back(st.id);
    }
  }

  std::map<std::uint32_t, std::uint32_t> owner_producer_op;
  std::map<std::uint32_t, std::uint32_t> state_to_owner;
  for (const GraphStateOwner& so : graph.state_owners) {
    state_to_owner[so.state_id] = so.owner_id;
  }

  std::uint32_t next_op_id = 0;
  std::optional<std::uint32_t> prev_op_id;
  std::optional<std::uint32_t> residual_stream_op;
  std::map<std::uint32_t, bool> layer_mixer_states_attached;
  std::map<std::uint32_t, bool> layer_ple_states_attached;

  const auto add_unique_dep = [](GraphOp& op, std::uint32_t dep_id) {
    if (dep_id != op.id &&
        std::find(op.dependencies.begin(), op.dependencies.end(), dep_id) ==
            op.dependencies.end()) {
      op.dependencies.push_back(dep_id);
    }
  };

  const auto attach_state_dependencies = [&](GraphOp& op) {
    for (const std::uint32_t sid : op.state_ids) {
      const std::uint32_t oid = state_to_owner[sid];
      const auto prod_it = owner_producer_op.find(oid);
      if (prod_it == owner_producer_op.end()) {
        owner_producer_op[oid] = op.id;
      } else {
        add_unique_dep(op, prod_it->second);
      }
    }
  };

  for (auto& [key, binding_ids] : grouped_bindings) {
    GraphOp op;
    op.id = next_op_id++;
    op.kind = key.kind;
    if (key.stage_bucket == 1) {
      op.layer = key.layer;
      op.name = "layer_" + std::to_string(key.layer) + "_" + key.suffix;
    } else {
      op.name = key.suffix;
    }
    op.weight_bindings = std::move(binding_ids);

    if (prev_op_id.has_value()) {
      add_unique_dep(op, *prev_op_id);
    }
    if (op.kind == GraphOpKind::kResidualAdd &&
        residual_stream_op.has_value()) {
      // Explicit skip-connection dependency from the live residual row.
      add_unique_dep(op, *residual_stream_op);
    }

    if (op.layer.has_value() && !layer_mixer_states_attached[*op.layer] &&
        (op.kind == GraphOpKind::kAttention ||
         op.kind == GraphOpKind::kLinearAttention)) {
      if (const auto it = mixer_states_by_layer.find(*op.layer);
          it != mixer_states_by_layer.end()) {
        op.state_ids = it->second;
        layer_mixer_states_attached[*op.layer] = true;
      }
    } else if (op.layer.has_value() && !layer_ple_states_attached[*op.layer] &&
               op.kind == GraphOpKind::kPerLayerEmbedding) {
      if (const auto it = ple_states_by_layer.find(*op.layer);
          it != ple_states_by_layer.end()) {
        op.state_ids = it->second;
        layer_ple_states_attached[*op.layer] = true;
      }
    }

    attach_state_dependencies(op);
    if (op.kind == GraphOpKind::kTokenEmbedding ||
        op.kind == GraphOpKind::kResidualAdd || key.suffix == "layer_scalar") {
      residual_stream_op = op.id;
    }
    prev_op_id = op.id;
    graph.ops.push_back(std::move(op));
  }

  // Attach any remaining layer states when a synthetic fixture declares state
  // without corresponding mixer or PLE bindings.
  for (const auto& [layer_idx, sids] : mixer_states_by_layer) {
    if (layer_mixer_states_attached[layer_idx]) {
      continue;
    }
    GraphOp op;
    op.id = next_op_id++;
    op.layer = layer_idx;
    op.kind = GraphOpKind::kAttention;
    op.name = "layer_" + std::to_string(layer_idx) + "_state";
    op.state_ids = sids;
    if (prev_op_id.has_value()) {
      op.dependencies.push_back(*prev_op_id);
    }
    attach_state_dependencies(op);
    prev_op_id = op.id;
    graph.ops.push_back(std::move(op));
  }
  for (const auto& [layer_idx, sids] : ple_states_by_layer) {
    if (layer_ple_states_attached[layer_idx]) {
      continue;
    }
    GraphOp op;
    op.id = next_op_id++;
    op.layer = layer_idx;
    op.kind = GraphOpKind::kPerLayerEmbedding;
    op.name = "layer_" + std::to_string(layer_idx) + "_ple_state";
    op.state_ids = sids;
    if (prev_op_id.has_value()) {
      op.dependencies.push_back(*prev_op_id);
    }
    attach_state_dependencies(op);
    prev_op_id = op.id;
    graph.ops.push_back(std::move(op));
  }

  const std::string canonical =
      internal::write_json(serialize_graph_body(graph));
  graph.graph_id =
      internal::to_hex(internal::sha256(internal::as_bytes(canonical)));
  return graph;
}

Result<LogicalGraph> load_or_compile_logical_graph(
    const models::ModelStore& store, const models::ResolvedModel& model,
    bool* reused_out) {
  if (reused_out != nullptr) {
    *reused_out = false;
  }

  // Check the deterministic (artifact_id, selection) index on disk FIRST so
  // healthy repeat loads reuse the persisted graph without recompiling it.
  const std::filesystem::path index_path =
      graph_index_path(store, model.artifact.manifest.id, model.selection);
  std::error_code ec;
  if (const auto indexed_id = try_read_indexed_graph_id(index_path, model);
      indexed_id.has_value() && internal::is_safe_relative_path(*indexed_id)) {
    const std::filesystem::path cached_path =
        store.state()->derived / "graphs" / *indexed_id / "graph.json";
    if (std::filesystem::is_regular_file(cached_path, ec) && !ec) {
      if (auto existing_text =
              internal::read_file(cached_path, kMaxGraphJsonBytes, kStage);
          existing_text) {
        if (auto parsed = parse_graph(*existing_text, cached_path.string());
            parsed && parsed->graph_id == *indexed_id &&
            parsed->artifact_id == model.artifact.manifest.id &&
            parsed->selection == model.selection &&
            parsed->family == model.family) {
          if (reused_out != nullptr) {
            *reused_out = true;
          }
          return *parsed;
        }
      }
    }
  }

  auto compiled = compile_logical_graph(model);
  if (!compiled) {
    return std::unexpected(compiled.error());
  }

  const std::filesystem::path graph_dir =
      store.state()->derived / "graphs" / compiled->graph_id;
  const std::filesystem::path graph_path = graph_dir / "graph.json";

  bool graph_already_valid = false;
  if (std::filesystem::is_regular_file(graph_path, ec) && !ec) {
    if (auto existing_text =
            internal::read_file(graph_path, kMaxGraphJsonBytes, kStage);
        existing_text) {
      if (auto parsed = parse_graph(*existing_text, graph_path.string());
          parsed && *parsed == *compiled) {
        graph_already_valid = true;
      }
    }
  }

  if (!graph_already_valid) {
    std::filesystem::create_directories(graph_dir, ec);
    if (ec) {
      return fail(kStage, ErrorCode::kIo,
                  "could not create derived graph directory",
                  graph_dir.string());
    }
    auto written = internal::write_file_atomic(
        graph_path, serialize_graph(*compiled), kStage);
    if (!written) {
      return std::unexpected(written.error());
    }
  }

  std::filesystem::create_directories(index_path.parent_path(), ec);
  if (ec) {
    return fail(kStage, ErrorCode::kIo,
                "could not create derived graph index directory",
                index_path.parent_path().string());
  }
  auto index_written = internal::write_file_atomic(
      index_path, serialize_graph_index(*compiled), kStage);
  if (!index_written) {
    return std::unexpected(index_written.error());
  }
  if (graph_already_valid && reused_out != nullptr) {
    *reused_out = true;
  }
  return *compiled;
}

}  // namespace metallm::runtime
