#if __circle_build__ < 105
#error "Circle build 105 required to reliably compile this sample"
#endif

#include <imgui.h>
#include <backends/imgui_impl_glfw.h>
#include <backends/imgui_impl_opengl3.h>

#define GL_GLEXT_PROTOTYPES
#include <gl3w/GL/gl3w.h>
#include <GLFW/glfw3.h>
#include <cstdio>
#include <cstdlib>
#include <complex>
#include <memory>
#include <vector>
#include <atomic>
#include <thread>
#include <csignal>

#include <fstream>
#include "json.hpp"

// Interlacing
#include "adam7.hxx"

#include "imgui_bindings.hxx"

// Return true if any option has changed.
template<typename options_t>
bool render_imgui(options_t& options, const char* child_name = nullptr) {

  bool changed = false;
  if(!child_name || 
    ImGui::TreeNodeEx(child_name, ImGuiTreeNodeFlags_DefaultOpen)) {

    using namespace imgui;
    if constexpr(@has_attribute(options_t, url))
      ImGui::Text(@attribute(options_t, url));

    @meta for(int i = 0; i < @member_count(options_t); ++i) {{
      typedef @member_type(options_t, i) type_t;
      const char* name = @member_name(options_t, i);
      auto& value = @member_value(options, i);

      if constexpr(@member_has_attribute(options_t, i, color4)) {
        static_assert(std::is_same_v<type_t, vec4>);
        changed |= ImGui::ColorEdit4(name, &value.x);

      } else if constexpr(@member_has_attribute(options_t, i, color3)) {
        static_assert(std::is_same_v<type_t, vec3>);
        changed |= ImGui::ColorEdit3(name, &value.x);

      } else if constexpr(@member_has_attribute(options_t, i, range_float)) {
        auto range = @member_attribute(options_t, i, range_float);

        if constexpr(std::is_same_v<type_t, vec4>) {
          changed |= ImGui::SliderFloat4(name, &value.x, range.min, range.max);

        } else if constexpr(std::is_same_v<type_t, vec3>) {
          changed |= ImGui::SliderFloat3(name, &value.x, range.min, range.max);

        } else if constexpr(std::is_same_v<type_t, vec2>) {
          changed |= ImGui::SliderFloat2(name, &value.x, range.min, range.max);

        } else {
          static_assert(std::is_same_v<type_t, float>);
          changed |= ImGui::SliderFloat(name, &value, range.min, range.max);
        }

      } else if constexpr(@member_has_attribute(options_t, i, drag_float)) {
        auto drag = @member_attribute(options_t, i, drag_float);

        if constexpr(std::is_same_v<type_t, vec4>) {
          changed |= ImGui::DragFloat4(name, &value.x, drag);

        } else if constexpr(std::is_same_v<type_t, vec3>) {
          changed |= ImGui::DragFloat3(name, &value.x, drag);

        } else if constexpr(std::is_same_v<type_t, vec2>) {
          changed |= ImGui::DragFloat2(name, &value.x, drag);

        } else {
          static_assert(std::is_same_v<type_t, float>);
          changed |= ImGui::DragFloat(name, &value, drag);
        }

      } else if constexpr(@member_has_attribute(options_t, i, range_int)) {
        auto range = @member_attribute(options_t, i, range_int);

        if constexpr(std::is_same_v<type_t, ivec4>) {
          changed |= ImGui::SliderInt4(name, &value.x, range.min, range.max);

        } else if constexpr(std::is_same_v<type_t, ivec3>) {
          changed |= ImGui::SliderInt3(name, &value.x, range.min, range.max);

        } else if constexpr(std::is_same_v<type_t, ivec2>) {
          changed |= ImGui::SliderInt2(name, &value.x, range.min, range.max);

        } else {
          static_assert(std::is_same_v<type_t, int>);
          changed |= ImGui::SliderInt(name, &value, range.min, range.max);
        }

      } else if constexpr(std::is_same_v<type_t, bool>) {
        changed |= ImGui::Checkbox(name, &value);

      } else if constexpr(std::is_same_v<type_t, vec4>) {
        changed |= ImGui::DragFloat4(name, &value.x, .01f);

      } else if constexpr(std::is_same_v<type_t, vec3>) {
        changed |= ImGui::DragFloat3(name, &value.x, .01f);

      } else if constexpr(std::is_same_v<type_t, vec2>) {
        changed |= ImGui::DragFloat2(name, &value.x, .01f);
        
      } else if constexpr(std::is_same_v<type_t, float>) {
        changed |= ImGui::DragFloat(name, &value, .01f);
    
      } else if constexpr(std::is_same_v<type_t, int>) {
        changed |= ImGui::DragInt(name, &value);

      } else if constexpr(std::is_class_v<type_t>) {
        // Iterate over each data member.
        changed |= render_imgui(value, name);

      } else if constexpr(std::is_array_v<type_t>) {
        int i = 0;
        for(auto& item : value) {
          std::string s = name + ("[" + std::to_string(i++) + "]");
          changed |= ImGui::DragFloat(s.c_str(), &item, .01f);
        }
      }
    }}

    if(child_name)
      ImGui::TreePop();
  }

  return changed;
}

////////////////////////////////////////////////////////////////////////////////

#include "shadertoy_interface.hxx"

// Load the JSON file.
#ifndef WEIGHTS_JSON_FILENAME
#define WEIGHTS_JSON_FILENAME "bunny.json"
#endif

@meta std::vector<float> weights_vector, biases_vector;

@meta+ {
  std::ifstream i(WEIGHTS_JSON_FILENAME);

  if(!i.is_open()) {
    fprintf(stderr, "cannot open scene file %s\n", WEIGHTS_JSON_FILENAME);
    exit(1);
  }
  
  nlohmann::json weights_json;
  i>> weights_json;

  // Load the weights and biases into meta vectors.
  for(auto& j2 : weights_json["weights"])
    weights_vector.push_back((float)j2.get<double>());
  for(auto& j2 : weights_json["biases"])
    biases_vector.push_back((float)j2.get<double>());
}

// Create constexpr arrays for the weights and biases.
// NOTE: Extend Circle to allow sourcing directly on std::vector.
constexpr float weights[] = @array(weights_vector.data(), weights_vector.size());
constexpr float biases[] = @array(biases_vector.data(), biases_vector.size());

constexpr const char* titles[] {
  "Neural SDF - Private weights",
  "Neural SDF - UBO weights"
};

template<bool use_members>
struct [[
  .imgui::title=titles[(int)use_members],
  .imgui::url="https://www.shadertoy.com/view/wdVfzz"
]] bunny_t {

  vec4 render(vec2 frag_coord, shadertoy_uniforms_t u) {
    vec2 p = (frag_coord / u.resolution) * 2 - 1;
    p.x *= u.resolution.x / u.resolution.y;

    // ray cast
    float rx = ((u.mouse.y / u.resolution.y) - 0.5f) * 3;    
    float ry = ((u.mouse.x / u.resolution.x) - 0.5f) * 6;
    
    // camera
    mat3 m = rotY(ry) * rotX(-rx);
    vec3 ro = m * vec3(0, 0, 1.5) * Zoom;
    vec3 rd = m * normalize(vec3(p, -2));
            
    bool hit=false;
    vec3 hitPos = raycast(ro, rd, hit);

    vec4 color;
    if codegen(__is_spirv_target) {
      vec3 n = normalize(cross(glfrag_dFdx(hitPos), glfrag_dFdy(hitPos)));
      color = vec4(hit ? n * .5f + .5f : 0.f, 1);

    } else {
      color = hit ? vec4(1, 0, 0, 0) : vec4(0);
    }

    return color;
  }

  float leakyReLU(float x) {
    return max(0.0f, x) + 0.1f * min(0.0f, x);
  }

  static constexpr int H = 32; // size of hidden layers

  // compute MLP network layer
  // Note array_t deduction for Circle SPIR-V depointerization bug.
  template<int N, int M, typename array_t>
  void computeLayer(array_t& I, int wi, int bi, array_t& O, bool relu) {
    if constexpr(use_members) {
      @meta for(int i=0; i<M; i++) {{
        // Compile-time loop unrolling is crucial here. Without this, the
        // program runs 100x slower.
        float r = 0.0f;
        @meta for(int j=0; j<N; j++)
          r += I[j] * weights[i*N+j+wi];
          
        r += biases[i+bi];
        O[i] = relu ? leakyReLU(r) : r;
      }}

    } else {
      @meta for(int i=0; i<M; i++) {{
        float r = 0.0f;
        @meta for(int j=0; j<N; j++)
          r += I[j] * ::weights[i*N+j+wi];
          
        r += ::biases[i+bi];
        O[i] = relu ? leakyReLU(r) : r;
      }}
    }
  }

  // evaluate network at position p
  // returns distance to nearest surface
  float network(vec3 p)
  {
      // temp storage
      float _out[H];
      float _out2[H];
      
      // input
      _out2[0] = p.x;
      _out2[1] = p.y;
      _out2[2] = p.z;
      
      int wi = 0;
      int bi = 0;
      
      // layer 0 (input)
      computeLayer<3, H>(_out2, wi, bi, _out, true);
      wi += H*3;
      bi += H;
          
      // layer 1
      computeLayer<H, H>(_out, wi, bi, _out2, true);
      wi += H*H;
      bi += H;
      
    // layer 2
      computeLayer<H, H>(_out2, wi, bi, _out, true);
      wi += H*H;
      bi += H;
      
    // layer 3
      computeLayer<H, H>(_out, wi, bi, _out2, true);
      wi += H*H;
      bi += H;
      
      // layer 4 (output)
      computeLayer<H, 1>(_out2, wi, bi, _out, true);
      
      return tanh(_out[0]);
  }

  float sphere(vec3 p, float r)
  {
      return length(p) - r;
  }

  // cast ray using sphere tracing
  vec3 raycast(vec3 ro, vec3 rd, bool& hit)
  {
      hit = false;
      vec3 pos = ro;

      for(int i=0; i<maxSteps; i++)
      {
          float d = network(pos);
          if (abs(d) < .001f * hitThreshold) {
              hit = true;
              break;
          }
          pos += d*rd;
      }
      return pos;
  }

  mat3 rotX(float a)
  {
      float sa = sin(a);
      float ca = cos(a);
      return mat3(1.0, 0.0, 0.0, 0.0, ca, -sa, 0.0, sa, ca);
  }

  mat3 rotY(float a)
  {
      float sa = sin(a);
      float ca = cos(a);
      return mat3(ca, 0.0, sa, 0.0, 1.0, 0.0, -sa, 0, ca);
  }

  [[.imgui::range_int {1, 64}]] int maxSteps = 20;
  [[.imgui::drag_float=.01]] float hitThreshold = 1;
  [[.imgui::range_float { .1, 3 }]] float Zoom = 1;

  @meta if(use_members) {
    float weights[::weights.length] = { @pack_nontype(::weights)... };
    float biases[::biases.length] = { @pack_nontype(::biases)... }; 
  }
};

enum typename class shader_program_t {
  bunny_t<false>,
  bunny_t<true>,
};


////////////////////////////////////////////////////////////////////////////////

#include "shadertoy_app.hxx"
