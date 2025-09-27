"""Visualization module for function selection and test data mapping."""

from bokeh.plotting import figure, show, output_file
from bokeh.layouts import gridplot
from bokeh.models import HoverTool
from bokeh.palettes import Category10
from .exceptions import ErrorsInDatabase

class FunctionVisualizer:
    """Visualizer for ideal functions."""
    
    def __init__(self, width=800, height=400, testing_mode=False):
        self.width = width
        self.height = height
        self.colors = Category10[10]
        self.testing_mode = testing_mode
    
    def visualize_selected_functions(self, ideal_data, selected_functions):
        """Create plot for selected ideal functions."""
        if self.testing_mode:
            return
            
        # Store data for combined plot
        self.ideal_data = ideal_data
        self.selected_functions = selected_functions

class TestDataVisualizer:
    """Visualizer for test data mapping results."""
    
    def __init__(self, width=800, height=400):
        self.width = width
        self.height = height
        self.colors = Category10[10]
    
    def visualize_test_mapping(self, test_results, ideal_data, selected_functions, output_path="results.html"):
        """Plot both selected functions and test data mapping in one page."""
        try:
            output_file(output_path)
            
            # Create selected functions plot
            p1 = figure(
                title="4 Selected Ideal Functions",
                x_axis_label="X",
                y_axis_label="Y",
                width=self.width,
                height=self.height,
                tools="pan,wheel_zoom,box_zoom,reset,save"
            )
            
            x = ideal_data['x']
            for i, func in enumerate(selected_functions[:4]):
                p1.line(x, ideal_data[func], legend_label=f"Function {i+1}: {func}", 
                      line_width=3, color=self.colors[i])
            
            p1.legend.location = "top_left"
            p1.legend.click_policy = "hide"
            
            # Create test mapping plot
            p2 = figure(
                title="Test Data Mapping with Deviations",
                x_axis_label="X",
                y_axis_label="Y",
                width=self.width,
                height=self.height,
                tools="pan,wheel_zoom,box_zoom,reset,save"
            )
            
            # Plot ideal functions
            for i, func in enumerate(selected_functions):
                p2.line(x, ideal_data[func], legend_label=f"Ideal {func}", 
                      line_width=2, color=self.colors[i], alpha=0.7)
            
            # Plot mapped test points
            mapped_data = test_results[test_results['ideal_func'].notna()]
            if not mapped_data.empty:
                hover = HoverTool(tooltips=[
                    ("X", "@x"),
                    ("Y", "@y"),
                    ("Deviation", "@delta_y"),
                    ("Ideal Function", "@ideal_func")
                ])
                p2.add_tools(hover)
                
                p2.circle(mapped_data['x'], mapped_data['y'], 
                        size=8, color='red', alpha=0.8, legend_label="Mapped Test Points")
            
            # Plot unmapped test points
            unmapped_data = test_results[test_results['ideal_func'].isna()]
            if not unmapped_data.empty:
                p2.triangle(unmapped_data['x'], unmapped_data['y'], 
                          size=8, color='orange', alpha=0.8, legend_label="Unmapped Test Points")
            
            p2.legend.location = "top_left"
            
            # Combine plots in a grid layout
            layout = gridplot([[p1], [p2]])
            show(layout)
            
        except Exception as e:
            raise ErrorsInDatabase(f"Failed to plot combined results: {str(e)}")