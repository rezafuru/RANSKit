#include "ranskit/core.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace ranskit {
namespace {

struct ArrayInput {
  py::array array;
  Int32View view;
};

[[noreturn]] void array_error(const std::string& message, bool table) {
  if (table) {
    throw InvalidTableError(message);
  }
  throw InvalidInputError(message);
}

void validate_integer_source(const py::array& source, const char* name,
                             bool table) {
  const char kind = source.dtype().kind();
  if (kind == 'i') {
    if (source.size() == 0) {
      return;
    }
    auto values =
        py::array_t<int64_t, py::array::c_style | py::array::forcecast>::
            ensure(source);
    if (!values) {
      array_error(std::string(name) + " cannot be read as integers", table);
    }
    const auto* data = values.data();
    for (py::ssize_t index = 0; index < values.size(); ++index) {
      if (data[index] < std::numeric_limits<int32_t>::min() ||
          data[index] > std::numeric_limits<int32_t>::max()) {
        array_error(std::string(name) + " is outside int32 range", table);
      }
    }
    return;
  }
  if (kind == 'u') {
    if (source.size() == 0) {
      return;
    }
    auto values =
        py::array_t<uint64_t, py::array::c_style | py::array::forcecast>::
            ensure(source);
    if (!values) {
      array_error(std::string(name) + " cannot be read as integers", table);
    }
    const auto* data = values.data();
    for (py::ssize_t index = 0; index < values.size(); ++index) {
      if (data[index] >
          static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        array_error(std::string(name) + " is outside int32 range", table);
      }
    }
    return;
  }
  array_error(std::string(name) + " must contain non-boolean integers", table);
}

py::array require_array(py::handle object, const char* name, int dimensions,
                        bool force, bool table) {
  py::array array;
  if (force) {
    auto source = py::array::ensure(object);
    if (!source) {
      array_error(std::string(name) + " cannot be converted to an array", table);
    }
    if (source.size() != 0 || py::isinstance<py::array>(object)) {
      validate_integer_source(source, name, table);
    }
    auto converted =
        py::array_t<int32_t, py::array::c_style | py::array::forcecast>::
            ensure(source);
    if (!converted) {
      array_error(std::string(name) + " cannot be converted to int32", table);
    }
    array = std::move(converted);
  } else {
    if (!py::isinstance<py::array>(object)) {
      array_error(std::string(name) + " must be a NumPy array", table);
    }
    array = py::reinterpret_borrow<py::array>(object);
    if (!array.dtype().is(py::dtype::of<int32_t>())) {
      array_error(std::string(name) + " must have dtype int32", table);
    }
    if ((array.flags() & py::array::c_style) == 0) {
      array_error(std::string(name) + " must be C-contiguous", table);
    }
  }
  if (dimensions >= 0 && array.ndim() != dimensions) {
    array_error(std::string(name) + " has the wrong rank", table);
  }
  if (array.size() != 0 &&
      reinterpret_cast<uintptr_t>(array.data()) % alignof(int32_t) != 0) {
    array_error(std::string(name) + " is not int32-aligned", table);
  }
  return array;
}

ArrayInput require_vector(py::handle object, const char* name, bool force) {
  py::array array = require_array(object, name, -1, force, false);
  if (array.ndim() != 1) {
    throw InvalidInputError(std::string(name) + " must be one-dimensional");
  }
  const auto size = static_cast<size_t>(array.size());
  const auto* data = static_cast<const int32_t*>(array.data());
  return ArrayInput{std::move(array), Int32View{data, size}};
}

std::shared_ptr<CdfTable> make_table(py::handle cdfs_object,
                                     py::handle lengths_object,
                                     py::handle offsets_object, bool force) {
  py::array lengths =
      require_array(lengths_object, "cdf_lengths", 1, force, true);
  py::array offsets =
      require_array(offsets_object, "offsets", 1, force, true);
  py::array cdfs;
  if (!force || py::isinstance<py::array>(cdfs_object)) {
    cdfs = require_array(cdfs_object, "cdfs", 2, force, true);
  } else {
    if (!py::isinstance<py::sequence>(cdfs_object) ||
        py::isinstance<py::str>(cdfs_object) ||
        py::isinstance<py::bytes>(cdfs_object)) {
      throw InvalidTableError("cdfs must be a two-dimensional array or row sequence");
    }
    const auto rows = static_cast<size_t>(lengths.size());
    py::sequence source =
        py::reinterpret_borrow<py::sequence>(cdfs_object);
    if (static_cast<size_t>(py::len(source)) != rows) {
      throw InvalidTableError("CDF row, length, and offset counts must match");
    }
    const auto* length_data = static_cast<const int32_t*>(lengths.data());
    size_t columns = 0;
    for (size_t index = 0; index < rows; ++index) {
      if (length_data[index] < 0) {
        throw InvalidTableError("CDF length is outside the supplied row");
      }
      columns =
          std::max(columns, static_cast<size_t>(length_data[index]));
    }
    py::array_t<int32_t> dense(
        {static_cast<py::ssize_t>(rows),
         static_cast<py::ssize_t>(columns)});
    std::fill_n(dense.mutable_data(), dense.size(), int32_t{0});
    for (size_t index = 0; index < rows; ++index) {
      py::array row = require_array(
          source[static_cast<py::ssize_t>(index)], "CDF row", 1, true, true);
      if (row.size() < static_cast<py::ssize_t>(length_data[index])) {
        throw InvalidTableError("CDF row is shorter than its declared length");
      }
      std::memcpy(
          dense.mutable_data(static_cast<py::ssize_t>(index), 0),
          row.data(),
          static_cast<size_t>(length_data[index]) * sizeof(int32_t));
    }
    cdfs = std::move(dense);
  }
  return std::make_shared<CdfTable>(
      static_cast<const int32_t*>(cdfs.data()),
      static_cast<size_t>(cdfs.shape(0)),
      static_cast<size_t>(cdfs.shape(1)),
      static_cast<const int32_t*>(lengths.data()),
      static_cast<size_t>(lengths.size()),
      static_cast<const int32_t*>(offsets.data()),
      static_cast<size_t>(offsets.size()));
}

std::string require_payload(py::handle object) {
  if (PyObject_CheckBuffer(object.ptr()) == 0) {
    throw InvalidInputError("payload must support the buffer protocol");
  }
  Py_buffer view{};
  if (PyObject_GetBuffer(object.ptr(), &view, PyBUF_CONTIG_RO) != 0) {
    throw py::error_already_set();
  }
  try {
    if (view.len < 0 ||
        (view.len != 0 && view.buf == nullptr) ||
        view.itemsize != 1 ||
        PyBuffer_IsContiguous(&view, 'C') == 0) {
      throw InvalidInputError(
          "payload must be a contiguous byte buffer");
    }
    std::string payload;
    if (view.len != 0) {
      payload.assign(static_cast<const char*>(view.buf),
                     static_cast<size_t>(view.len));
    }
    PyBuffer_Release(&view);
    return payload;
  } catch (...) {
    PyBuffer_Release(&view);
    throw;
  }
}

py::array_t<int32_t> make_array(const std::vector<int32_t>& values) {
  py::array_t<int32_t> output(static_cast<py::ssize_t>(values.size()));
  if (!values.empty()) {
    std::memcpy(output.mutable_data(), values.data(),
                values.size() * sizeof(int32_t));
  }
  return output;
}

class CompatibilityGuard {
 public:
  explicit CompatibilityGuard(std::atomic_flag& busy) : busy_(busy) {
    if (busy_.test_and_set(std::memory_order_acquire)) {
      throw ConcurrentUseError("session is already in use");
    }
  }

  ~CompatibilityGuard() {
    busy_.clear(std::memory_order_release);
  }

 private:
  std::atomic_flag& busy_;
};

class CompatibilityRansEncoder {
 public:
  py::bytes encode_with_indexes(py::handle symbols_object,
                                py::handle indexes_object,
                                py::handle cdfs_object,
                                py::handle lengths_object,
                                py::handle offsets_object) const {
    ArrayInput symbols = require_vector(symbols_object, "symbols", true);
    ArrayInput indexes = require_vector(indexes_object, "indexes", true);
    auto table =
        make_table(cdfs_object, lengths_object, offsets_object, true);
    IndexedRansCoder coder(table);
    std::string output;
    {
      py::gil_scoped_release release;
      output = coder.encode(symbols.view, indexes.view);
    }
    return py::bytes(output);
  }
};

class CompatibilityBufferedRansEncoder {
 public:
  void encode_with_indexes(py::handle symbols_object,
                           py::handle indexes_object,
                           py::handle cdfs_object,
                           py::handle lengths_object,
                           py::handle offsets_object) {
    ArrayInput symbols = require_vector(symbols_object, "symbols", true);
    ArrayInput indexes = require_vector(indexes_object, "indexes", true);
    auto candidate =
        make_table(cdfs_object, lengths_object, offsets_object, true);
    CompatibilityGuard guard(busy_);
    if (!table_) {
      auto encoder = std::make_unique<BufferedEncoder>(candidate);
      {
        py::gil_scoped_release release;
        encoder->append(symbols.view, indexes.view);
      }
      table_ = std::move(candidate);
      encoder_ = std::move(encoder);
      return;
    }
    py::gil_scoped_release release;
    encoder_->append_with_table(std::move(candidate), symbols.view,
                                indexes.view);
  }

  py::bytes flush() {
    CompatibilityGuard guard(busy_);
    if (!encoder_) {
      throw StateError("buffered encoder has no input");
    }
    std::string output;
    {
      py::gil_scoped_release release;
      output = encoder_->finish();
    }
    encoder_.reset();
    table_.reset();
    return py::bytes(output);
  }

 private:
  std::shared_ptr<CdfTable> table_;
  std::unique_ptr<BufferedEncoder> encoder_;
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
};

class CompatibilityRansDecoder {
 public:
  py::list decode_with_indexes(py::handle payload_object,
                               py::handle indexes_object,
                               py::handle cdfs_object,
                               py::handle lengths_object,
                               py::handle offsets_object) const {
    std::string payload = require_payload(payload_object);
    ArrayInput indexes = require_vector(indexes_object, "indexes", true);
    auto table =
        make_table(cdfs_object, lengths_object, offsets_object, true);
    IndexedRansCoder coder(table);
    std::vector<int32_t> output;
    {
      py::gil_scoped_release release;
      output = coder.decode(payload, indexes.view);
    }
    return py::cast(output);
  }

  void set_stream(py::handle payload_object) {
    std::string payload = require_payload(payload_object);
    CompatibilityGuard guard(busy_);
    payload_ = std::move(payload);
    table_.reset();
    decoder_.reset();
    has_stream_ = true;
  }

  py::list decode_stream(py::handle indexes_object,
                         py::handle cdfs_object,
                         py::handle lengths_object,
                         py::handle offsets_object) {
    ArrayInput indexes = require_vector(indexes_object, "indexes", true);
    auto candidate =
        make_table(cdfs_object, lengths_object, offsets_object, true);
    CompatibilityGuard guard(busy_);
    if (!has_stream_) {
      throw StateError("decoder stream is not set");
    }
    if (!table_) {
      auto decoder = std::make_unique<StreamDecoder>(candidate, payload_);
      table_ = candidate;
      decoder_ = std::move(decoder);
    }
    std::vector<int32_t> output;
    {
      py::gil_scoped_release release;
      output = decoder_->read_with_table(std::move(candidate), indexes.view);
    }
    return py::cast(output);
  }

 private:
  std::string payload_;
  std::shared_ptr<CdfTable> table_;
  std::unique_ptr<StreamDecoder> decoder_;
  std::atomic_flag busy_ = ATOMIC_FLAG_INIT;
  bool has_stream_ = false;
};

}
}

PYBIND11_MODULE(_core, module) {
  using namespace ranskit;

  py::register_exception<InvalidTableError>(
      module, "InvalidTableError", PyExc_ValueError);
  py::register_exception<InvalidInputError>(
      module, "InvalidInputError", PyExc_ValueError);
  py::register_exception<InvalidBitstreamError>(
      module, "InvalidBitstreamError", PyExc_ValueError);
  auto state_error = py::register_exception<StateError>(
      module, "StateError", PyExc_RuntimeError);
  py::register_exception<ConcurrentUseError>(
      module, "ConcurrentUseError", state_error.ptr());

  py::class_<CdfTable, std::shared_ptr<CdfTable>>(module, "CdfTable")
      .def(py::init([](py::handle cdfs, py::handle lengths,
                       py::handle offsets) {
        return make_table(cdfs, lengths, offsets, false);
      }))
      .def_property_readonly("distributions", &CdfTable::distributions);

  py::class_<IndexedRansCoder>(module, "IndexedRansCoder")
      .def(py::init([](std::shared_ptr<CdfTable> table) {
        return std::make_unique<IndexedRansCoder>(std::move(table));
      }))
      .def("encode",
           [](const IndexedRansCoder& coder, py::handle symbols_object,
              py::handle indexes_object) {
             ArrayInput symbols =
                 require_vector(symbols_object, "symbols", false);
             ArrayInput indexes =
                 require_vector(indexes_object, "indexes", false);
             std::string output;
             {
               py::gil_scoped_release release;
               output = coder.encode(symbols.view, indexes.view);
             }
             return py::bytes(output);
           })
      .def("decode",
           [](const IndexedRansCoder& coder, py::handle payload_object,
              py::handle indexes_object) {
             std::string payload = require_payload(payload_object);
             ArrayInput indexes =
                 require_vector(indexes_object, "indexes", false);
             std::vector<int32_t> output;
             {
               py::gil_scoped_release release;
               output = coder.decode(payload, indexes.view);
             }
             return make_array(output);
           });

  py::class_<BufferedEncoder>(module, "BufferedEncoder")
      .def(py::init([](std::shared_ptr<CdfTable> table) {
        return std::make_unique<BufferedEncoder>(std::move(table));
      }))
      .def("append",
           [](BufferedEncoder& encoder, py::handle symbols_object,
              py::handle indexes_object) {
             ArrayInput symbols =
                 require_vector(symbols_object, "symbols", false);
             ArrayInput indexes =
                 require_vector(indexes_object, "indexes", false);
             py::gil_scoped_release release;
             encoder.append(symbols.view, indexes.view);
           })
      .def("finish", [](BufferedEncoder& encoder) {
        std::string output;
        {
          py::gil_scoped_release release;
          output = encoder.finish();
        }
        return py::bytes(output);
      });

  py::class_<StreamDecoder>(module, "StreamDecoder")
      .def(py::init([](std::shared_ptr<CdfTable> table,
                       py::handle payload_object) {
        return std::make_unique<StreamDecoder>(
            std::move(table), require_payload(payload_object));
      }))
      .def("read",
           [](StreamDecoder& decoder, py::handle indexes_object) {
             ArrayInput indexes =
                 require_vector(indexes_object, "indexes", false);
             std::vector<int32_t> output;
             {
               py::gil_scoped_release release;
               output = decoder.read(indexes.view);
             }
             return make_array(output);
           })
      .def("finish", [](StreamDecoder& decoder) {
        py::gil_scoped_release release;
        decoder.finish();
      })
      .def_property_readonly(
          "bytes_consumed", &StreamDecoder::bytes_consumed)
      .def_property_readonly(
          "symbols_decoded", &StreamDecoder::symbols_decoded);

  py::class_<CompatibilityRansEncoder>(module, "RansEncoder")
      .def(py::init<>())
      .def("encode_with_indexes",
           &CompatibilityRansEncoder::encode_with_indexes);

  py::class_<CompatibilityBufferedRansEncoder>(
      module, "BufferedRansEncoder")
      .def(py::init<>())
      .def("encode_with_indexes",
           &CompatibilityBufferedRansEncoder::encode_with_indexes)
      .def("flush", &CompatibilityBufferedRansEncoder::flush);

  py::class_<CompatibilityRansDecoder>(module, "RansDecoder")
      .def(py::init<>())
      .def("decode_with_indexes",
           &CompatibilityRansDecoder::decode_with_indexes)
      .def("set_stream", &CompatibilityRansDecoder::set_stream)
      .def("decode_stream", &CompatibilityRansDecoder::decode_stream);
}
