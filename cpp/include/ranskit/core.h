#ifndef RANSKIT_CORE_H
#define RANSKIT_CORE_H

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace ranskit {

class InvalidTableError : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

class InvalidInputError : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

class InvalidBitstreamError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class StateError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class ConcurrentUseError : public StateError {
 public:
  using StateError::StateError;
};

struct Int32View {
  const int32_t* data;
  size_t size;
};

namespace detail {

struct EncodeSymbol {
  uint64_t reciprocal_frequency;
  uint32_t frequency;
  uint32_t bias;
  uint32_t complement_frequency;
  uint32_t reciprocal_shift;
};

}

class CdfTable {
 public:
  CdfTable(const int32_t* cdfs, size_t rows, size_t columns,
           const int32_t* lengths, size_t length_count,
           const int32_t* offsets, size_t offset_count);

  size_t distributions() const noexcept;
  void validate_indexes(Int32View indexes) const;

 private:
  friend class BufferedEncoder;
  friend class StreamDecoder;

  const int32_t* row(size_t index) const noexcept;
  const detail::EncodeSymbol* encode_row(size_t index) const noexcept;
  int32_t length(size_t index) const noexcept;
  int32_t offset(size_t index) const noexcept;

  size_t distributions_;
  std::vector<size_t> row_starts_;
  std::vector<size_t> encode_row_starts_;
  std::vector<int32_t> cdfs_;
  std::vector<detail::EncodeSymbol> encode_symbols_;
  std::vector<int32_t> lengths_;
  std::vector<int32_t> offsets_;
};

class BufferedEncoder {
 public:
  explicit BufferedEncoder(std::shared_ptr<const CdfTable> table);
  BufferedEncoder(const BufferedEncoder&) = delete;
  BufferedEncoder& operator=(const BufferedEncoder&) = delete;

  void append(Int32View symbols, Int32View indexes);
  void append_with_table(std::shared_ptr<const CdfTable> table,
                         Int32View symbols, Int32View indexes);
  std::string finish();

 private:
  struct Action {
    const detail::EncodeSymbol* symbol;
    uint8_t bypass_value;
    bool bypass;
  };

  void append_impl(const CdfTable& table, Int32View symbols,
                   Int32View indexes);
  std::string encode_actions() const;

  std::shared_ptr<const CdfTable> table_;
  std::vector<std::shared_ptr<const CdfTable>> retained_tables_;
  std::vector<Action> actions_;
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  bool finished_ = false;
};

class StreamDecoder {
 public:
  StreamDecoder(std::shared_ptr<const CdfTable> table, std::string payload);
  StreamDecoder(const StreamDecoder&) = delete;
  StreamDecoder& operator=(const StreamDecoder&) = delete;

  std::vector<int32_t> read(Int32View indexes);
  std::vector<int32_t> read_with_table(
      std::shared_ptr<const CdfTable> table, Int32View indexes);
  void finish();

  size_t bytes_consumed() const;
  size_t symbols_decoded() const;

 private:
  uint32_t load_word();
  uint32_t read_bypass();
  int32_t read_symbol(const CdfTable& table, size_t table_index);
  std::vector<int32_t> read_impl(const CdfTable& table, Int32View indexes);

  std::shared_ptr<const CdfTable> table_;
  std::string payload_;
  size_t cursor_ = 0;
  uint64_t state_ = 0;
  size_t symbols_decoded_ = 0;
  mutable std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  bool failed_ = false;
  bool finished_ = false;
};

class IndexedRansCoder {
 public:
  explicit IndexedRansCoder(std::shared_ptr<const CdfTable> table);

  std::string encode(Int32View symbols, Int32View indexes) const;
  std::vector<int32_t> decode(const std::string& payload,
                              Int32View indexes) const;

 private:
  std::shared_ptr<const CdfTable> table_;
};

}

#endif
