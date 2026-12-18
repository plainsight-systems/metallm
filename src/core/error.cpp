#include "metallm/core/error.hpp"

namespace metallm {

std::string_view stage_name(Stage stage) {
  switch (stage) {
    case Stage::kConfiguration:
      return "configuration";
    case Stage::kResolution:
      return "resolution";
    case Stage::kDiscovery:
      return "discovery";
    case Stage::kTransfer:
      return "transfer";
    case Stage::kVerification:
      return "verification";
    case Stage::kPublication:
      return "publication";
    case Stage::kStore:
      return "store";
    case Stage::kInspection:
      return "inspection";
    case Stage::kAdaptation:
      return "adaptation";
    case Stage::kTokenization:
      return "tokenization";
    case Stage::kPlanning:
      return "planning";
    case Stage::kPreparation:
      return "preparation";
    case Stage::kInference:
      return "inference";
  }
  return "unknown";
}

std::string_view error_code_name(ErrorCode code) {
  switch (code) {
    case ErrorCode::kInvalidArgument:
      return "invalid_argument";
    case ErrorCode::kNotFound:
      return "not_found";
    case ErrorCode::kAlreadyExists:
      return "already_exists";
    case ErrorCode::kPermissionDenied:
      return "permission_denied";
    case ErrorCode::kIo:
      return "io";
    case ErrorCode::kNetwork:
      return "network";
    case ErrorCode::kProtocol:
      return "protocol";
    case ErrorCode::kIntegrity:
      return "integrity";
    case ErrorCode::kMalformed:
      return "malformed";
    case ErrorCode::kUnsupported:
      return "unsupported";
    case ErrorCode::kLimitExceeded:
      return "limit_exceeded";
    case ErrorCode::kInconsistent:
      return "inconsistent";
    case ErrorCode::kBusy:
      return "busy";
    case ErrorCode::kCancelled:
      return "cancelled";
    case ErrorCode::kIncompleteAssessment:
      return "incomplete_assessment";
    case ErrorCode::kIneligible:
      return "ineligible";
    case ErrorCode::kResourceExhausted:
      return "resource_exhausted";
  }
  return "unknown";
}

}  // namespace metallm
