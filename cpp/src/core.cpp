#include "ranskit/core.h"

#include <limits>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace ranskit {
namespace {

constexpr uint64_t kRansLowerBound = uint64_t{1} << 31;
constexpr uint32_t kPrecision = 16;
constexpr uint32_t kBypassPrecision = 4;
constexpr uint32_t kBypassMask = (uint32_t{1} << kBypassPrecision) - 1;
constexpr size_t kMaxBypassNibbles = 9;
constexpr size_t kMaxActionsPerSymbol = 11;

class SessionGuard {
 public:
  explicit SessionGuard(std::atomic_flag& flag) : flag_(flag) {
    if (flag_.test_and_set(std::memory_order_acquire)) {
      throw ConcurrentUseError("session is already in use");
    }
  }

  ~SessionGuard() {
    flag_.clear(std::memory_order_release);
  }

 private:
  std::atomic_flag& flag_;
};

void store_le32(char* output, uint32_t value) {
  output[0] = static_cast<char>(value);
  output[1] = static_cast<char>(value >> 8);
  output[2] = static_cast<char>(value >> 16);
  output[3] = static_cast<char>(value >> 24);
}

uint64_t multiply_high(uint64_t left, uint64_t right) {
#if defined(_MSC_VER)
  return __umulh(left, right);
#elif defined(__GNUC__) || defined(__clang__)
  return static_cast<uint64_t>(
      (static_cast<unsigned __int128>(left) * right) >> 64);
#else
#error Unsupported compiler
#endif
}

void put_symbol(uint64_t& state, std::vector<uint32_t>& words, size_t& cursor,
                const detail::EncodeSymbol& symbol) {
  const uint64_t maximum =
      ((kRansLowerBound >> kPrecision) << 32) * symbol.frequency;
  uint64_t current = state;
  if (current >= maximum) {
    if (cursor == 0) {
      throw std::length_error("encoder output size overflow");
    }
    words[--cursor] = static_cast<uint32_t>(current);
    current >>= 32;
  }
  const uint64_t quotient =
      multiply_high(current, symbol.reciprocal_frequency) >>
      symbol.reciprocal_shift;
  state = current + symbol.bias +
          quotient * symbol.complement_frequency;
}

void put_bypass(uint64_t& state, std::vector<uint32_t>& words, size_t& cursor,
                uint32_t value) {
  const uint32_t frequency = uint32_t{1} << (kPrecision - kBypassPrecision);
  const uint64_t maximum =
      ((kRansLowerBound >> kPrecision) << 32) * frequency;
  uint64_t current = state;
  if (current >= maximum) {
    if (cursor == 0) {
      throw std::length_error("encoder output size overflow");
    }
    words[--cursor] = static_cast<uint32_t>(current);
    current >>= 32;
  }
  state = (current << kBypassPrecision) | value;
}

}

CdfTable::CdfTable(const int32_t* cdfs, size_t rows, size_t columns,
                   const int32_t* lengths, size_t length_count,
                   const int32_t* offsets, size_t offset_count)
    : distributions_(rows) {
  if (rows == 0) {
    throw InvalidTableError("CDF table must contain at least one row");
  }
  if (cdfs == nullptr || lengths == nullptr || offsets == nullptr) {
    throw InvalidTableError("CDF table buffers must not be null");
  }
  if (length_count != rows || offset_count != rows) {
    throw InvalidTableError("CDF row, length, and offset counts must match");
  }
  if (columns < 3) {
    throw InvalidTableError("CDF rows must provide at least three entries");
  }
  if (rows > static_cast<size_t>(std::numeric_limits<int32_t>::max())) {
    throw InvalidTableError("CDF row count exceeds int32 index range");
  }
  const size_t maximum_elements =
      static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max()) /
      sizeof(int32_t);
  if (columns > maximum_elements ||
      rows > maximum_elements / columns) {
    throw InvalidTableError("CDF dense shape exceeds addressable memory");
  }

  row_starts_.reserve(rows);
  lengths_.reserve(rows);
  offsets_.assign(offsets, offsets + rows);
  for (size_t row_index = 0; row_index < rows; ++row_index) {
    const int32_t row_length = lengths[row_index];
    if (row_length < 3 ||
        static_cast<size_t>(row_length) > columns) {
      throw InvalidTableError("CDF length is outside the supplied row");
    }
    if (cdfs_.size() >
        cdfs_.max_size() - static_cast<size_t>(row_length)) {
      throw InvalidTableError("CDF table size overflow");
    }
    const int32_t* source = cdfs + row_index * columns;
    if (source[0] != 0 || source[row_length - 1] != 65536) {
      throw InvalidTableError("CDF endpoints must be 0 and 65536");
    }
    for (int32_t entry = 0; entry < row_length - 1; ++entry) {
      if (source[entry] < 0 || source[entry] > 65536 ||
          source[entry + 1] <= source[entry]) {
        throw InvalidTableError("CDF entries must be strictly increasing");
      }
    }
    row_starts_.push_back(cdfs_.size());
    encode_row_starts_.push_back(encode_symbols_.size());
    lengths_.push_back(row_length);
    cdfs_.insert(cdfs_.end(), source, source + row_length);
    if (encode_symbols_.size() >
        encode_symbols_.max_size() -
            static_cast<size_t>(row_length - 1)) {
      throw InvalidTableError("prepared CDF table size overflow");
    }
    for (int32_t entry = 0; entry < row_length - 1; ++entry) {
      const uint32_t start = static_cast<uint32_t>(source[entry]);
      const uint32_t frequency =
          static_cast<uint32_t>(source[entry + 1] - source[entry]);
      detail::EncodeSymbol symbol{};
      symbol.frequency = frequency;
      symbol.complement_frequency = (uint32_t{1} << kPrecision) - frequency;
      if (frequency < 2) {
        symbol.reciprocal_frequency = ~uint64_t{0};
        symbol.reciprocal_shift = 0;
        symbol.bias = start + (uint32_t{1} << kPrecision) - 1;
      } else {
        uint32_t shift = 0;
        while (frequency > (uint32_t{1} << shift)) {
          ++shift;
        }
        uint64_t low_source = frequency - 1;
        const uint64_t high_source = uint64_t{1} << (shift + 31);
        const uint64_t high_quotient = high_source / frequency;
        low_source += (high_source % frequency) << 32;
        const uint64_t low_quotient = low_source / frequency;
        symbol.reciprocal_frequency =
            low_quotient + (high_quotient << 32);
        symbol.reciprocal_shift = shift - 1;
        symbol.bias = start;
      }
      encode_symbols_.push_back(symbol);
    }
  }
}

size_t CdfTable::distributions() const noexcept {
  return distributions_;
}

void CdfTable::validate_indexes(Int32View indexes) const {
  if (indexes.size != 0 && indexes.data == nullptr) {
    throw InvalidInputError("index buffer must not be null");
  }
  for (size_t position = 0; position < indexes.size; ++position) {
    const int32_t index = indexes.data[position];
    if (index < 0 || static_cast<size_t>(index) >= distributions_) {
      throw InvalidInputError("CDF index is outside the table");
    }
  }
}

const int32_t* CdfTable::row(size_t index) const noexcept {
  return cdfs_.data() + row_starts_[index];
}

const detail::EncodeSymbol* CdfTable::encode_row(
    size_t index) const noexcept {
  return encode_symbols_.data() + encode_row_starts_[index];
}

int32_t CdfTable::length(size_t index) const noexcept {
  return lengths_[index];
}

int32_t CdfTable::offset(size_t index) const noexcept {
  return offsets_[index];
}

BufferedEncoder::BufferedEncoder(std::shared_ptr<const CdfTable> table)
    : table_(std::move(table)) {
  if (!table_) {
    throw InvalidTableError("CDF table must not be null");
  }
}

std::string BufferedEncoder::encode_actions() const {
  if (actions_.size() > std::numeric_limits<size_t>::max() - 2) {
    throw std::length_error("encoder action count overflow");
  }
  std::vector<uint32_t> words(actions_.size() + 2);
  size_t cursor = words.size();
  uint64_t state = kRansLowerBound;
  for (size_t index = actions_.size(); index > 0; --index) {
    const auto& action = actions_[index - 1];
    if (action.bypass) {
      put_bypass(state, words, cursor, action.bypass_value);
    } else {
      put_symbol(state, words, cursor, *action.symbol);
    }
  }
  if (cursor < 2) {
    throw std::length_error("encoder output size overflow");
  }
  cursor -= 2;
  words[cursor] = static_cast<uint32_t>(state);
  words[cursor + 1] = static_cast<uint32_t>(state >> 32);
  const size_t output_words = words.size() - cursor;
  if (output_words > std::numeric_limits<size_t>::max() / 4) {
    throw std::length_error("encoder byte size overflow");
  }
  std::string output(output_words * 4, '\0');
  for (size_t index = 0; index < output_words; ++index) {
    store_le32(output.data() + index * 4, words[cursor + index]);
  }
  return output;
}

void BufferedEncoder::append(Int32View symbols, Int32View indexes) {
  SessionGuard guard(busy_);
  append_impl(*table_, symbols, indexes);
}

void BufferedEncoder::append_with_table(
    std::shared_ptr<const CdfTable> table, Int32View symbols,
    Int32View indexes) {
  SessionGuard guard(busy_);
  if (!table) {
    throw InvalidTableError("CDF table must not be null");
  }
  if (symbols.size != 0) {
    if (retained_tables_.size() == retained_tables_.max_size()) {
      throw InvalidInputError("too many retained CDF tables");
    }
    retained_tables_.reserve(retained_tables_.size() + 1);
  }
  append_impl(*table, symbols, indexes);
  if (symbols.size != 0) {
    retained_tables_.push_back(std::move(table));
  }
}

void BufferedEncoder::append_impl(const CdfTable& table, Int32View symbols,
                                  Int32View indexes) {
  if (finished_) {
    throw StateError("encoder is finished");
  }
  if (symbols.size != indexes.size) {
    throw InvalidInputError("symbols and indexes must have equal length");
  }
  if (symbols.size != 0 && symbols.data == nullptr) {
    throw InvalidInputError("symbol buffer must not be null");
  }
  table.validate_indexes(indexes);
  if (symbols.size > std::numeric_limits<size_t>::max() /
                         kMaxActionsPerSymbol) {
    throw InvalidInputError("symbol count is too large");
  }

  std::vector<Action> pending;
  pending.reserve(symbols.size);
  for (size_t position = 0; position < symbols.size; ++position) {
    const size_t table_index = static_cast<size_t>(indexes.data[position]);
    const detail::EncodeSymbol* encode_row = table.encode_row(table_index);
    const int64_t maximum = table.length(table_index) - 2;
    const int64_t centered =
        static_cast<int64_t>(symbols.data[position]) -
        static_cast<int64_t>(table.offset(table_index));
    int64_t value = centered;
    uint64_t raw_value = 0;
    if (value < 0) {
      raw_value = static_cast<uint64_t>(-value) * 2 - 1;
      value = maximum;
    } else if (value >= maximum) {
      raw_value = static_cast<uint64_t>(value - maximum) * 2;
      value = maximum;
    }
    const size_t symbol_index = static_cast<size_t>(value);
    pending.push_back(
        Action{&encode_row[symbol_index], 0, false});
    if (value != maximum) {
      continue;
    }
    uint64_t remaining = raw_value;
    size_t bypass_count = 0;
    while (remaining != 0) {
      ++bypass_count;
      remaining >>= kBypassPrecision;
    }
    if (bypass_count > kMaxBypassNibbles) {
      throw InvalidInputError("symbol requires too many bypass values");
    }
    size_t count_value = bypass_count;
    while (count_value >= kBypassMask) {
      pending.push_back(
          Action{nullptr, static_cast<uint8_t>(kBypassMask), true});
      count_value -= kBypassMask;
    }
    pending.push_back(
        Action{nullptr, static_cast<uint8_t>(count_value), true});
    for (size_t bypass = 0; bypass < bypass_count; ++bypass) {
      pending.push_back(
          Action{nullptr,
                 static_cast<uint8_t>((raw_value >>
                                       (bypass * kBypassPrecision)) &
                                      kBypassMask),
                 true});
    }
  }
  if (actions_.size() > actions_.max_size() - pending.size()) {
    throw InvalidInputError("encoder action count is too large");
  }
  actions_.insert(actions_.end(), pending.begin(), pending.end());
}

std::string BufferedEncoder::finish() {
  SessionGuard guard(busy_);
  if (finished_) {
    throw StateError("encoder is finished");
  }
  std::string output = encode_actions();
  finished_ = true;
  actions_.clear();
  retained_tables_.clear();
  return output;
}

StreamDecoder::StreamDecoder(std::shared_ptr<const CdfTable> table,
                             std::string payload)
    : table_(std::move(table)), payload_(std::move(payload)) {
  if (!table_) {
    throw InvalidTableError("CDF table must not be null");
  }
  if (payload_.size() < 8 || payload_.size() % 4 != 0) {
    throw InvalidBitstreamError(
        "rANS payload must contain at least two complete words");
  }
  const uint64_t low = load_word();
  const uint64_t high = load_word();
  state_ = low | (high << 32);
  if (state_ < kRansLowerBound) {
    throw InvalidBitstreamError("initial rANS state is below the lower bound");
  }
}

uint32_t StreamDecoder::load_word() {
  if (cursor_ > payload_.size() || payload_.size() - cursor_ < 4) {
    throw InvalidBitstreamError("truncated rANS payload");
  }
  const auto* input =
      reinterpret_cast<const unsigned char*>(payload_.data() + cursor_);
  const uint32_t value =
      static_cast<uint32_t>(input[0]) |
      (static_cast<uint32_t>(input[1]) << 8) |
      (static_cast<uint32_t>(input[2]) << 16) |
      (static_cast<uint32_t>(input[3]) << 24);
  cursor_ += 4;
  return value;
}

uint32_t StreamDecoder::read_bypass() {
  const uint32_t value = static_cast<uint32_t>(state_) & kBypassMask;
  state_ >>= kBypassPrecision;
  if (state_ < kRansLowerBound) {
    state_ = (state_ << 32) | load_word();
  }
  return value;
}

int32_t StreamDecoder::read_symbol(const CdfTable& table,
                                   size_t table_index) {
  const int32_t* cdf = table.row(table_index);
  const int32_t row_length = table.length(table_index);
  const uint32_t cumulative = static_cast<uint32_t>(state_) & 65535;
  size_t symbol_index = 0;
  if (row_length <= 17) {
    size_t upper_index = 1;
    while (cdf[upper_index] <= static_cast<int32_t>(cumulative)) {
      ++upper_index;
    }
    symbol_index = upper_index - 1;
  } else {
    size_t lower_index = 0;
    size_t upper_index = static_cast<size_t>(row_length - 1);
    while (upper_index - lower_index > 1) {
      const size_t middle = (lower_index + upper_index) >> 1;
      if (cdf[middle] <= static_cast<int32_t>(cumulative)) {
        lower_index = middle;
      } else {
        upper_index = middle;
      }
    }
    symbol_index = lower_index;
  }
  const uint32_t start = static_cast<uint32_t>(cdf[symbol_index]);
  const uint32_t frequency =
      static_cast<uint32_t>(cdf[symbol_index + 1] - cdf[symbol_index]);
  state_ = static_cast<uint64_t>(frequency) * (state_ >> kPrecision) +
           cumulative - start;
  if (state_ < kRansLowerBound) {
    state_ = (state_ << 32) | load_word();
  }

  const int64_t maximum = row_length - 2;
  int64_t value = static_cast<int64_t>(symbol_index);
  if (value == maximum) {
    size_t bypass_count = 0;
    uint32_t digit = 0;
    do {
      digit = read_bypass();
      if (digit > kMaxBypassNibbles - bypass_count) {
        throw InvalidBitstreamError("bypass count exceeds the int32 domain");
      }
      bypass_count += digit;
    } while (digit == kBypassMask);
    uint64_t raw_value = 0;
    for (size_t bypass = 0; bypass < bypass_count; ++bypass) {
      raw_value |= static_cast<uint64_t>(read_bypass())
                   << (bypass * kBypassPrecision);
    }
    if ((raw_value & 1) != 0) {
      value = -static_cast<int64_t>((raw_value >> 1) + 1);
    } else {
      const uint64_t positive = (raw_value >> 1) +
                                static_cast<uint64_t>(maximum);
      if (positive >
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw InvalidBitstreamError("decoded value is outside int64");
      }
      value = static_cast<int64_t>(positive);
    }
  }
  const int64_t decoded =
      value + static_cast<int64_t>(table.offset(table_index));
  if (decoded < std::numeric_limits<int32_t>::min() ||
      decoded > std::numeric_limits<int32_t>::max()) {
    throw InvalidBitstreamError("decoded value is outside int32");
  }
  return static_cast<int32_t>(decoded);
}

std::vector<int32_t> StreamDecoder::read(Int32View indexes) {
  SessionGuard guard(busy_);
  return read_impl(*table_, indexes);
}

std::vector<int32_t> StreamDecoder::read_with_table(
    std::shared_ptr<const CdfTable> table, Int32View indexes) {
  SessionGuard guard(busy_);
  if (!table) {
    throw InvalidTableError("CDF table must not be null");
  }
  return read_impl(*table, indexes);
}

std::vector<int32_t> StreamDecoder::read_impl(const CdfTable& table,
                                              Int32View indexes) {
  if (finished_) {
    throw StateError("decoder is finished");
  }
  if (failed_) {
    throw StateError("decoder is failed");
  }
  table.validate_indexes(indexes);
  std::vector<int32_t> output;
  if (indexes.size > output.max_size()) {
    throw InvalidInputError("index count is too large");
  }
  output.reserve(indexes.size);
  try {
    for (size_t position = 0; position < indexes.size; ++position) {
      output.push_back(read_symbol(
          table, static_cast<size_t>(indexes.data[position])));
    }
    if (symbols_decoded_ >
        std::numeric_limits<size_t>::max() - indexes.size) {
      throw InvalidInputError("decoded symbol count overflow");
    }
    symbols_decoded_ += indexes.size;
  } catch (...) {
    failed_ = true;
    throw;
  }
  return output;
}

void StreamDecoder::finish() {
  SessionGuard guard(busy_);
  if (finished_) {
    throw StateError("decoder is finished");
  }
  if (failed_) {
    throw StateError("decoder is failed");
  }
  if (cursor_ != payload_.size()) {
    failed_ = true;
    throw InvalidBitstreamError("rANS payload has trailing words");
  }
  if (state_ != kRansLowerBound) {
    failed_ = true;
    throw InvalidBitstreamError("rANS state is not terminal");
  }
  finished_ = true;
}

size_t StreamDecoder::bytes_consumed() const {
  SessionGuard guard(busy_);
  return cursor_;
}

size_t StreamDecoder::symbols_decoded() const {
  SessionGuard guard(busy_);
  return symbols_decoded_;
}

IndexedRansCoder::IndexedRansCoder(std::shared_ptr<const CdfTable> table)
    : table_(std::move(table)) {
  if (!table_) {
    throw InvalidTableError("CDF table must not be null");
  }
}

std::string IndexedRansCoder::encode(Int32View symbols,
                                     Int32View indexes) const {
  BufferedEncoder encoder(table_);
  encoder.append(symbols, indexes);
  return encoder.finish();
}

std::vector<int32_t> IndexedRansCoder::decode(
    const std::string& payload, Int32View indexes) const {
  StreamDecoder decoder(table_, payload);
  std::vector<int32_t> output = decoder.read(indexes);
  decoder.finish();
  return output;
}

}
